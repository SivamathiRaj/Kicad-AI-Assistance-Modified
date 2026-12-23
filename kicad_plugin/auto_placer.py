"""Design-rule-aware PCB auto-arrangement for the KiCad AI Assistant plugin.

Pure-stdlib placement logic (no ``kcaa`` or ``pcbnew`` dependency at import
time) so it runs identically inside KiCad's bundled Python and under pytest.
``pcbnew`` helpers are imported lazily only inside board extraction/apply
functions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from typing import Any

_POWER_NET_NAMES = frozenset({"GND", "AGND", "DGND", "PGND", "VCC", "VDD", "+5V", "+3V3", "+3.3V"})
_CARDINAL_ROTATIONS = (0.0, 90.0, 180.0, 270.0)


@dataclass(frozen=True)
class DesignRules:
    """Effective board design constraints extracted from ``.kicad_pro`` / pcbnew."""

    min_clearance: float = 0.2
    copper_edge_clearance: float = 0.5
    min_track_width: float = 0.2
    hole_clearance: float = 0.25

    @property
    def courtyard_gap_mm(self) -> float:
        """Minimum edge-to-edge gap between adjacent footprint courtyards.

        Allows routing channels and silkscreen label breathing room per PCB
        assembly/DFM guidelines.
        """
        return round(max(2.0, self.min_clearance * 4.0, self.hole_clearance * 2.0), 4)


@dataclass(frozen=True)
class PadInfo:
    """Pad position relative to footprint origin at 0 deg and its net name."""

    dx: float
    dy: float
    net: str
    is_tht: bool = False


@dataclass
class FootprintInfo:
    """Snapshot of one footprint's 0-degree geometry, nets, and bounding box."""

    ref: str
    x: float
    y: float
    rotation: float
    layer: str
    # Courtyard / body bounds relative to footprint origin (x, y) at 0 degrees
    rel_min_x: float
    rel_min_y: float
    rel_max_x: float
    rel_max_y: float
    locked: bool = False
    has_tht: bool = False
    pads: list[PadInfo] = field(default_factory=list)
    allow_rotation: bool = True

    @property
    def width(self) -> float:
        return max(0.5, self.rel_max_x - self.rel_min_x)

    @property
    def height(self) -> float:
        return max(0.5, self.rel_max_y - self.rel_min_y)

    @property
    def area(self) -> float:
        return self.width * self.height

    @staticmethod
    def _rot_xy(dx: float, dy: float, angle_deg: float) -> tuple[float, float]:
        """Rotate ``(dx, dy)`` in KiCad screen coordinates (+X right, +Y down)."""
        rad = math.radians(angle_deg)
        c = math.cos(rad)
        s = math.sin(rad)
        return (dx * c + dy * s, -dx * s + dy * c)

    def rel_bbox_at_rot(self, rotation: float) -> tuple[float, float, float, float]:
        """Return relative ``(min_x, min_y, max_x, max_y)`` at *rotation* degrees."""
        corners = (
            self._rot_xy(self.rel_min_x, self.rel_min_y, rotation),
            self._rot_xy(self.rel_min_x, self.rel_max_y, rotation),
            self._rot_xy(self.rel_max_x, self.rel_min_y, rotation),
            self._rot_xy(self.rel_max_x, self.rel_max_y, rotation),
        )
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        return (min(xs), min(ys), max(xs), max(ys))

    def bbox_at(
        self,
        cx: float,
        cy: float,
        gap: float = 0.0,
        rotation: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Return world ``(min_x, min_y, max_x, max_y)`` at ``(cx, cy, rotation)``."""
        rot = self.rotation if rotation is None else rotation
        rmin_x, rmin_y, rmax_x, rmax_y = self.rel_bbox_at_rot(rot)
        half_gap = gap / 2.0
        return (
            cx + rmin_x - half_gap,
            cy + rmin_y - half_gap,
            cx + rmax_x + half_gap,
            cy + rmax_y + half_gap,
        )

    def pads_at(
        self, cx: float, cy: float, rotation: float | None = None
    ) -> list[tuple[float, float, str]]:
        """Return world ``(px, py, net)`` for all connected pads at ``(cx, cy, rotation)``."""
        rot = self.rotation if rotation is None else rotation
        out: list[tuple[float, float, str]] = []
        for pad in self.pads:
            if not pad.net:
                continue
            rx, ry = self._rot_xy(pad.dx, pad.dy, rot)
            out.append((cx + rx, cy + ry, pad.net))
        return out


@dataclass
class ArrangementResult:
    """Output of :func:`arrange_components`."""

    placements: dict[str, tuple[float, float, float]]
    board_outline: tuple[float, float, float, float]
    hpwl_before: float
    hpwl_after: float
    crossings_before: int
    crossings_after: int
    design_rules: DesignRules
    courtyard_gap_mm: float
    collision_count: int
    outline_updated: bool = False


def _snap(value: float, grid_mm: float) -> float:
    """Snap *value* to the nearest multiple of *grid_mm*."""
    if grid_mm <= 0:
        return round(value, 4)
    return round(round(value / grid_mm) * grid_mm, 4)


def _boxes_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    """Return True if two axis-aligned boxes strictly overlap."""
    eps = 1e-6
    return a[0] < b[2] - eps and a[2] > b[0] + eps and a[1] < b[3] - eps and a[3] > b[1] + eps


def _sides_can_collide(fp_a: FootprintInfo, fp_b: FootprintInfo) -> bool:
    """Same-side or through-hole footprints can collide on courtyard/body."""
    if fp_a.has_tht or fp_b.has_tht:
        return True
    return fp_a.layer == fp_b.layer


def _find_project_file(board_path: str) -> str | None:
    """Return the companion ``.kicad_pro`` path if it exists on disk."""
    if not board_path:
        return None
    stem, _ = os.path.splitext(board_path)
    candidate = stem + ".kicad_pro"
    if os.path.isfile(candidate):
        return candidate
    return None


def read_design_rules(board_path: str, board: Any = None) -> DesignRules:
    """Read effective design rules from ``.kicad_pro`` and/or a ``pcbnew.BOARD``.

    Uses pure stdlib JSON reading for ``.kicad_pro`` (no ``kcaa`` dependency),
    falling back to ``board.GetDesignSettings()`` if present.
    """
    min_clearance = 0.0
    netclass_clearance = 0.2
    copper_edge_clearance = 0.5
    min_track_width = 0.2
    hole_clearance = 0.25

    pro_path = _find_project_file(board_path)
    if pro_path is not None:
        try:
            with open(pro_path, encoding="utf-8") as fh:
                pro = json.load(fh)
            rules = pro.get("board", {}).get("design_settings", {}).get("rules", {})
            if isinstance(rules, dict):
                if rules.get("min_clearance") is not None:
                    min_clearance = float(rules["min_clearance"])
                if rules.get("min_copper_edge_clearance") is not None:
                    copper_edge_clearance = float(rules["min_copper_edge_clearance"])
                if rules.get("min_track_width") is not None:
                    min_track_width = float(rules["min_track_width"])
                if rules.get("min_hole_clearance") is not None:
                    hole_clearance = float(rules["min_hole_clearance"])
            classes = pro.get("net_settings", {}).get("classes", [])
            if isinstance(classes, list):
                for cls in classes:
                    if isinstance(cls, dict) and cls.get("name") == "Default":
                        if cls.get("clearance") is not None:
                            netclass_clearance = float(cls["clearance"])
                        if cls.get("track_width") is not None:
                            min_track_width = max(min_track_width, float(cls["track_width"]))
                        break
        except Exception:
            pass

    if board is not None:
        try:
            import pcbnew as _pcbnew

            ds = board.GetDesignSettings()
            edge_mm = _pcbnew.ToMM(ds.m_CopperEdgeClearance)
            if edge_mm > 0:
                copper_edge_clearance = edge_mm
            track_mm = _pcbnew.ToMM(ds.m_TrackMinWidth)
            if track_mm > 0:
                min_track_width = max(min_track_width, track_mm)
            default_clr = _pcbnew.ToMM(ds.GetDefault().GetClearance())
            if default_clr > 0:
                netclass_clearance = default_clr
        except Exception:
            pass

    effective_clearance = max(min_clearance, netclass_clearance, 0.2)
    return DesignRules(
        min_clearance=round(effective_clearance, 4),
        copper_edge_clearance=round(max(copper_edge_clearance, 0.2), 4),
        min_track_width=round(max(min_track_width, 0.1), 4),
        hole_clearance=round(max(hole_clearance, 0.2), 4),
    )


def _net_weight(net: str) -> float:
    return 0.4 if net.upper() in _POWER_NET_NAMES else 2.0


def _segments_cross(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Return True if open line segments ``a1-a2`` and ``b1-b2`` properly cross."""
    eps = 1e-6
    # Shared endpoints are connections, not crossings
    for pa in (a1, a2):
        for pb in (b1, b2):
            if abs(pa[0] - pb[0]) < eps and abs(pa[1] - pb[1]) < eps:
                return False

    if (
        max(a1[0], a2[0]) < min(b1[0], b2[0]) + eps
        or max(b1[0], b2[0]) < min(a1[0], a2[0]) + eps
        or max(a1[1], a2[1]) < min(b1[1], b2[1]) + eps
        or max(b1[1], b2[1]) < min(a1[1], a2[1]) + eps
    ):
        return False

    def _cross(o: tuple[float, float], p: tuple[float, float], q: tuple[float, float]) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    d1 = _cross(a1, a2, b1)
    d2 = _cross(a1, a2, b2)
    d3 = _cross(b1, b2, a1)
    d4 = _cross(b1, b2, a2)
    return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    )


def _signal_mst_edges(
    footprints: list[FootprintInfo],
    positions: dict[str, tuple[float, float, float]],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Build minimum-spanning-tree edges per signal net to estimate ratsnest."""
    net_pts: dict[str, list[tuple[float, float]]] = {}
    for fp in footprints:
        px, py, prot = positions[fp.ref]
        for x, y, net in fp.pads_at(px, py, prot):
            if net.upper() in _POWER_NET_NAMES:
                continue
            net_pts.setdefault(net, []).append((x, y))

    edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for pts in net_pts.values():
        if len(pts) < 2:
            continue
        # Prim's MST over pads of this net (matches KiCad ratsnest)
        visited = {0}
        while len(visited) < len(pts):
            best_u, best_v, best_d = 0, 0, float("inf")
            for u in visited:
                ux, uy = pts[u]
                for v in range(len(pts)):
                    if v in visited:
                        continue
                    d = math.hypot(ux - pts[v][0], uy - pts[v][1])
                    if d < best_d:
                        best_u, best_v, best_d = u, v, d
            visited.add(best_v)
            edges.append((pts[best_u], pts[best_v]))
    return edges


def _count_crossings(
    footprints: list[FootprintInfo],
    positions: dict[str, tuple[float, float, float]],
) -> int:
    """Count ratsnest crossings across signal nets."""
    edges = _signal_mst_edges(footprints, positions)
    count = 0
    for i in range(len(edges)):
        a1, a2 = edges[i]
        for j in range(i + 1, len(edges)):
            if _segments_cross(a1, a2, edges[j][0], edges[j][1]):
                count += 1
    return count


def _compute_hpwl(
    footprints: list[FootprintInfo],
    positions: dict[str, tuple[float, float, float]],
) -> float:
    """Compute weighted half-perimeter wirelength (HPWL) across all nets."""
    net_pts: dict[str, list[tuple[float, float]]] = {}
    for fp in footprints:
        px, py, prot = positions[fp.ref]
        for x, y, net in fp.pads_at(px, py, prot):
            net_pts.setdefault(net, []).append((x, y))
    total = 0.0
    for net, pts in net_pts.items():
        if len(pts) < 2:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        total += _net_weight(net) * ((max(xs) - min(xs)) + (max(ys) - min(ys)))
    return round(total, 3)


def _layout_score(
    footprints: list[FootprintInfo],
    positions: dict[str, tuple[float, float, float]],
) -> float:
    """Global PCB layout quality score (lower is better)."""
    hpwl = _compute_hpwl(footprints, positions)
    crossings = _count_crossings(footprints, positions)
    boxes = [
        fp.bbox_at(positions[fp.ref][0], positions[fp.ref][1], 0.0, positions[fp.ref][2])
        for fp in footprints
    ]
    bw = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    bh = max(b[3] for b in boxes) - min(b[1] for b in boxes)
    # Favor compact rectangular aspect ratio (~1.35:1) and aligned orientations
    compactness = 0.20 * (bw + bh) + 0.08 * abs(bw - 1.35 * bh)
    return hpwl + 8.0 * crossings + compactness


def _build_connectivity_adjacency(
    footprints: list[FootprintInfo],
) -> dict[str, dict[str, float]]:
    by_net: dict[str, set[str]] = {}
    for fp in footprints:
        for pad in fp.pads:
            if pad.net:
                by_net.setdefault(pad.net, set()).add(fp.ref)

    adj: dict[str, dict[str, float]] = {fp.ref: {} for fp in footprints}
    for net, refs in by_net.items():
        w = _net_weight(net)
        ref_list = sorted(refs)
        for i, r1 in enumerate(ref_list):
            for r2 in ref_list[i + 1 :]:
                adj[r1][r2] = adj[r1].get(r2, 0.0) + w
                adj[r2][r1] = adj[r2].get(r1, 0.0) + w
    return adj


def _order_footprints(footprints: list[FootprintInfo]) -> list[FootprintInfo]:
    """Order movable footprints greedily by connectivity then courtyard size."""
    movable = [fp for fp in footprints if not fp.locked]
    if len(movable) <= 1:
        return movable

    adj = _build_connectivity_adjacency(footprints)
    locked_refs = {fp.ref for fp in footprints if fp.locked}
    placed_refs: set[str] = set(locked_refs)
    remaining = {fp.ref: fp for fp in movable}
    ordered: list[FootprintInfo] = []

    if not placed_refs:
        anchor = max(
            movable,
            key=lambda fp: (len(fp.pads), sum(adj[fp.ref].values()), fp.area),
        )
        ordered.append(anchor)
        placed_refs.add(anchor.ref)
        del remaining[anchor.ref]

    while remaining:
        nxt = max(
            remaining.values(),
            key=lambda fp: (
                sum(adj[fp.ref].get(p, 0.0) for p in placed_refs),
                sum(adj[fp.ref].values()),
                fp.area,
            ),
        )
        ordered.append(nxt)
        placed_refs.add(nxt.ref)
        del remaining[nxt.ref]

    return ordered


def _force_directed_seed(
    footprints: list[FootprintInfo],
    center_x: float,
    center_y: float,
) -> dict[str, tuple[float, float]]:
    """Run lightweight spring-attraction + repulsion to find natural cluster targets."""
    adj = _build_connectivity_adjacency(footprints)
    pos = {
        fp.ref: (
            fp.x if fp.locked else center_x + (i % 3 - 1) * 4.0,
            fp.y if fp.locked else center_y + (i // 3 - 1) * 4.0,
        )
        for i, fp in enumerate(footprints)
    }
    by_ref = {fp.ref: fp for fp in footprints}

    for _ in range(45):
        new_pos: dict[str, tuple[float, float]] = {}
        for fp in footprints:
            if fp.locked:
                new_pos[fp.ref] = pos[fp.ref]
                continue
            cx, cy = pos[fp.ref]
            fx, fy = 0.0, 0.0
            for other_ref, w in adj[fp.ref].items():
                ox, oy = pos[other_ref]
                fx += w * (ox - cx) * 0.14
                fy += w * (oy - cy) * 0.14
            for other in footprints:
                if other.ref == fp.ref:
                    continue
                ox, oy = pos[other.ref]
                dx, dy = cx - ox, cy - oy
                dist = math.hypot(dx, dy) + 1e-4
                min_sep = 0.55 * (fp.width + other.width + fp.height + other.height) * 0.5
                if dist < min_sep:
                    push = (min_sep - dist) * 0.35
                    fx += (dx / dist) * push
                    fy += (dy / dist) * push
            fx += (center_x - cx) * 0.04
            fy += (center_y - cy) * 0.04
            new_pos[fp.ref] = (cx + fx, cy + fy)
        pos = new_pos
    return {r: (round(xy[0], 3), round(xy[1], 3)) for r, xy in pos.items() if r in by_ref}


def _spiral_offsets(max_radius_steps: int) -> list[tuple[int, int]]:
    """Deterministic outward spiral of integer grid offsets sorted by Euclidean distance."""
    pts = [
        (ix, iy)
        for ix in range(-max_radius_steps, max_radius_steps + 1)
        for iy in range(-max_radius_steps, max_radius_steps + 1)
    ]
    pts.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], abs(p[1]), abs(p[0])))
    return pts


def arrange_components(
    footprints: list[FootprintInfo],
    rules: DesignRules,
    board_bounds: tuple[float, float, float, float] | None = None,
    grid_mm: float = 0.5,
    courtyard_gap_mm: float | None = None,
    resize_outline_if_needed: bool = True,
) -> ArrangementResult:
    """Compute a collision-free, low-wirelength, low-crossing PCB arrangement.

    Optimizes both ``(x, y)`` positions and cardinal rotations
    (``0/90/180/270``) while strictly respecting courtyard clearances and
    ``copper_edge_clearance``.
    """
    gap = rules.courtyard_gap_mm if courtyard_gap_mm is None else max(0.0, courtyard_gap_mm)
    initial_positions = {fp.ref: (fp.x, fp.y, fp.rotation) for fp in footprints}
    hpwl_before = _compute_hpwl(footprints, initial_positions)
    crossings_before = _count_crossings(footprints, initial_positions)

    if not footprints:
        outline = board_bounds or (0.0, 0.0, 20.0, 20.0)
        return ArrangementResult({}, outline, 0.0, 0.0, 0, 0, rules, gap, 0, False)

    if board_bounds is not None:
        center_x = (board_bounds[0] + board_bounds[2]) / 2.0
        center_y = (board_bounds[1] + board_bounds[3]) / 2.0
    else:
        center_x = sum(fp.x for fp in footprints) / len(footprints)
        center_y = sum(fp.y for fp in footprints) / len(footprints)
    center_x = _snap(center_x, grid_mm)
    center_y = _snap(center_y, grid_mm)

    use_fixed_bounds = False
    usable_bounds: tuple[float, float, float, float] | None = None
    if board_bounds is not None:
        edge_clr = rules.copper_edge_clearance
        u_min_x = board_bounds[0] + edge_clr
        u_min_y = board_bounds[1] + edge_clr
        u_max_x = board_bounds[2] - edge_clr
        u_max_y = board_bounds[3] - edge_clr
        total_fp_area = sum((fp.width + gap) * (fp.height + gap) for fp in footprints)
        usable_area = max(0.0, u_max_x - u_min_x) * max(0.0, u_max_y - u_min_y)
        max_dim = max(max(fp.width, fp.height) for fp in footprints)
        fits_largest = (u_max_x - u_min_x) >= max_dim and (u_max_y - u_min_y) >= max_dim
        if (
            u_max_x > u_min_x
            and u_max_y > u_min_y
            and fits_largest
            and (usable_area >= total_fp_area * 1.15 or not resize_outline_if_needed)
        ):
            use_fixed_bounds = True
            usable_bounds = (u_min_x, u_min_y, u_max_x, u_max_y)

    positions: dict[str, tuple[float, float, float]] = {}
    placed: list[FootprintInfo] = []
    for fp in footprints:
        if fp.locked:
            positions[fp.ref] = (fp.x, fp.y, fp.rotation)
            placed.append(fp)

    ordered = _order_footprints(footprints)
    seed_pos = _force_directed_seed(footprints, center_x, center_y)

    def _placed_net_points() -> dict[str, list[tuple[float, float]]]:
        pts: dict[str, list[tuple[float, float]]] = {}
        for pfp in placed:
            px, py, prot = positions[pfp.ref]
            for x, y, net in pfp.pads_at(px, py, prot):
                pts.setdefault(net, []).append((x, y))
        return pts

    def _is_valid(
        fp: FootprintInfo,
        cx: float,
        cy: float,
        rot: float,
        ignore_ref: str | None = None,
    ) -> bool:
        box = fp.bbox_at(cx, cy, gap, rot)
        if usable_bounds is not None:
            raw_box = fp.bbox_at(cx, cy, 0.0, rot)
            if (
                raw_box[0] < usable_bounds[0] - 1e-6
                or raw_box[1] < usable_bounds[1] - 1e-6
                or raw_box[2] > usable_bounds[2] + 1e-6
                or raw_box[3] > usable_bounds[3] + 1e-6
            ):
                return False
        for other in placed:
            if other.ref == ignore_ref:
                continue
            if not _sides_can_collide(fp, other):
                continue
            ox, oy, orot = positions[other.ref]
            if _boxes_overlap(box, other.bbox_at(ox, oy, gap, orot)):
                return False
        return True

    def _candidate_score(
        fp: FootprintInfo,
        cx: float,
        cy: float,
        rot: float,
        net_pts: dict[str, list[tuple[float, float]]],
        placed_edges: list[tuple[tuple[float, float], tuple[float, float]]],
    ) -> float:
        cost = 0.0
        new_edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
        for px, py, net in fp.pads_at(cx, cy, rot):
            existing = net_pts.get(net)
            if not existing:
                continue
            xs = [p[0] for p in existing] + [px]
            ys = [p[1] for p in existing] + [py]
            cost += _net_weight(net) * ((max(xs) - min(xs)) + (max(ys) - min(ys)))
            if net.upper() not in _POWER_NET_NAMES:
                nearest = min(existing, key=lambda p: math.hypot(p[0] - px, p[1] - py))
                new_edges.append(((px, py), nearest))

        crossings = 0
        for e_new in new_edges:
            for e_old in placed_edges:
                if _segments_cross(e_new[0], e_new[1], e_old[0], e_old[1]):
                    crossings += 1

        dist_center = math.hypot(cx - center_x, cy - center_y)
        # Mild alignment preference with already-placed footprints
        align_bonus = 0.0
        for other in placed:
            ox, oy, _ = positions[other.ref]
            if abs(cx - ox) < 0.25 or abs(cy - oy) < 0.25:
                align_bonus += 0.2
        return cost + 8.0 * crossings + 0.06 * dist_center - min(align_bonus, 0.8)

    spiral = _spiral_offsets(55)
    step = max(grid_mm, 0.5)

    for idx, fp in enumerate(ordered):
        net_pts = _placed_net_points()
        placed_edges = _signal_mst_edges(placed, positions)
        rot_options = _CARDINAL_ROTATIONS if (fp.allow_rotation and idx > 0) else (fp.rotation,)

        best_choice: tuple[float, float, float] | None = None
        best_score = float("inf")

        for rot in rot_options:
            if idx == 0 and not placed:
                rmin_x, rmin_y, rmax_x, rmax_y = fp.rel_bbox_at_rot(rot)
                tx = _snap(center_x - (rmin_x + rmax_x) / 2.0, grid_mm)
                ty = _snap(center_y - (rmin_y + rmax_y) / 2.0, grid_mm)
            else:
                sum_wx = 0.0
                sum_wy = 0.0
                total_w = 0.0
                for pad in fp.pads:
                    if not pad.net or pad.net not in net_pts:
                        continue
                    rx, ry = fp._rot_xy(pad.dx, pad.dy, rot)
                    w = _net_weight(pad.net)
                    for ox, oy in net_pts[pad.net]:
                        sum_wx += w * (ox - rx)
                        sum_wy += w * (oy - ry)
                        total_w += w
                sx, sy = seed_pos.get(fp.ref, (center_x, center_y))
                if total_w > 0:
                    tx = _snap(0.75 * (sum_wx / total_w) + 0.25 * sx, grid_mm)
                    ty = _snap(0.75 * (sum_wy / total_w) + 0.25 * sy, grid_mm)
                else:
                    tx = _snap(sx, grid_mm)
                    ty = _snap(sy, grid_mm)

            valid_checked = 0
            for ix, iy in spiral:
                cx = _snap(tx + ix * step, grid_mm)
                cy = _snap(ty + iy * step, grid_mm)
                if not _is_valid(fp, cx, cy, rot):
                    continue
                score = _candidate_score(fp, cx, cy, rot, net_pts, placed_edges)
                if score < best_score:
                    best_score = score
                    best_choice = (cx, cy, rot)
                valid_checked += 1
                if valid_checked >= 20:
                    break

        if best_choice is None and resize_outline_if_needed:
            # Fixed board proved too tight once courtyards/gaps were enforced;
            # drop fixed-bounds constraint and flag outline_updated below.
            use_fixed_bounds = False
            usable_bounds = None
            for ix, iy in _spiral_offsets(80):
                cx = _snap(center_x + ix * step, grid_mm)
                cy = _snap(center_y + iy * step, grid_mm)
                if _is_valid(fp, cx, cy, fp.rotation):
                    best_choice = (cx, cy, fp.rotation)
                    break

        if best_choice is None:
            best_choice = (fp.x, fp.y, fp.rotation)

        positions[fp.ref] = best_choice
        placed.append(fp)

    # Stage 3: Global polish (rotation flips + grid nudges + pairwise swaps)
    nudge_steps = [(dx * step, dy * step) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)]
    cur_score = _layout_score(footprints, positions)
    for _ in range(3):
        improved = False
        # 3a. Rotation + nudge per movable footprint
        for fp in ordered:
            ox, oy, orot = positions[fp.ref]
            rots = _CARDINAL_ROTATIONS if fp.allow_rotation else (orot,)
            for rot in rots:
                for dx, dy in nudge_steps:
                    if dx == 0 and dy == 0 and rot == orot:
                        continue
                    nx = _snap(ox + dx, grid_mm)
                    ny = _snap(oy + dy, grid_mm)
                    if not _is_valid(fp, nx, ny, rot, ignore_ref=fp.ref):
                        continue
                    positions[fp.ref] = (nx, ny, rot)
                    new_score = _layout_score(footprints, positions)
                    if new_score < cur_score - 0.05:
                        cur_score = new_score
                        ox, oy, orot = nx, ny, rot
                        improved = True
                    else:
                        positions[fp.ref] = (ox, oy, orot)

        # 3b. Pairwise swaps between movable footprints
        for i in range(len(ordered)):
            fa = ordered[i]
            ax, ay, arot = positions[fa.ref]
            for j in range(i + 1, len(ordered)):
                fb = ordered[j]
                bx, by, brot = positions[fb.ref]
                # Try swapping positions (keeping each component's own orientation or swapping)
                positions[fa.ref] = (bx, by, arot)
                positions[fb.ref] = (ax, ay, brot)
                if _is_valid(fa, bx, by, arot, ignore_ref=fa.ref) and _is_valid(
                    fb, ax, ay, brot, ignore_ref=fb.ref
                ):
                    new_score = _layout_score(footprints, positions)
                    if new_score < cur_score - 0.05:
                        cur_score = new_score
                        ax, ay = bx, by
                        improved = True
                        continue
                positions[fa.ref] = (ax, ay, arot)
                positions[fb.ref] = (bx, by, brot)

        if not improved:
            break

    # Compute final board outline
    all_boxes = [
        fp.bbox_at(positions[fp.ref][0], positions[fp.ref][1], 0.0, positions[fp.ref][2])
        for fp in footprints
    ]
    edge_margin = max(rules.copper_edge_clearance + 1.0, 1.5)
    tight_outline = (
        _snap(min(b[0] for b in all_boxes) - edge_margin, 0.5),
        _snap(min(b[1] for b in all_boxes) - edge_margin, 0.5),
        _snap(max(b[2] for b in all_boxes) + edge_margin, 0.5),
        _snap(max(b[3] for b in all_boxes) + edge_margin, 0.5),
    )

    outline_updated = False
    if use_fixed_bounds and board_bounds is not None:
        final_outline = board_bounds
    else:
        final_outline = tight_outline
        outline_updated = board_bounds is None or tight_outline != board_bounds

    # Count any collisions
    collisions = 0
    for i, fp_a in enumerate(footprints):
        ax, ay, arot = positions[fp_a.ref]
        box_a = fp_a.bbox_at(ax, ay, gap, arot)
        for fp_b in footprints[i + 1 :]:
            if not _sides_can_collide(fp_a, fp_b):
                continue
            bx, by, brot = positions[fp_b.ref]
            if _boxes_overlap(box_a, fp_b.bbox_at(bx, by, gap, brot)):
                collisions += 1

    return ArrangementResult(
        placements=positions,
        board_outline=final_outline,
        hpwl_before=hpwl_before,
        hpwl_after=_compute_hpwl(footprints, positions),
        crossings_before=crossings_before,
        crossings_after=_count_crossings(footprints, positions),
        design_rules=rules,
        courtyard_gap_mm=gap,
        collision_count=collisions,
        outline_updated=outline_updated,
    )


# ---------------------------------------------------------------------------
# pcbnew integration (main thread only inside KiCad)
# ---------------------------------------------------------------------------


def extract_board_bounds(board: Any) -> tuple[float, float, float, float] | None:
    """Return ``(min_x, min_y, max_x, max_y)`` in mm from Edge.Cuts drawings, or None."""
    import pcbnew as _pcbnew

    xs: list[float] = []
    ys: list[float] = []
    for item in board.GetDrawings():
        if item.GetLayer() != _pcbnew.Edge_Cuts:
            continue
        bbox = item.GetBoundingBox()
        xs.extend([_pcbnew.ToMM(bbox.GetLeft()), _pcbnew.ToMM(bbox.GetRight())])
        ys.extend([_pcbnew.ToMM(bbox.GetTop()), _pcbnew.ToMM(bbox.GetBottom())])
    if not xs or not ys:
        return None
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if max_x - min_x < 1.0 or max_y - min_y < 1.0:
        return None
    return (round(min_x, 4), round(min_y, 4), round(max_x, 4), round(max_y, 4))


def extract_board_footprints(board: Any) -> list[FootprintInfo]:
    """Extract footprint 0-degree geometry, courtyard bboxes, and net-mapped pads."""
    import pcbnew as _pcbnew

    out: list[FootprintInfo] = []
    for fp in board.GetFootprints():
        pos = fp.GetPosition()
        fx = _pcbnew.ToMM(pos.x)
        fy = _pcbnew.ToMM(pos.y)
        orig_rot = fp.GetOrientationDegrees()
        layer = "B.Cu" if fp.GetLayer() == _pcbnew.B_Cu else "F.Cu"
        locked = bool(fp.IsLocked())

        # Temporarily measure at 0 degrees if rotated so rel_* is rotation-normalized
        if abs(orig_rot) > 1e-3:
            fp.SetOrientationDegrees(0.0)
        try:
            bbox = fp.GetBoundingBox(False, False)
            rel_min_x = _pcbnew.ToMM(bbox.GetLeft()) - fx
            rel_min_y = _pcbnew.ToMM(bbox.GetTop()) - fy
            rel_max_x = _pcbnew.ToMM(bbox.GetRight()) - fx
            rel_max_y = _pcbnew.ToMM(bbox.GetBottom()) - fy

            pads: list[PadInfo] = []
            has_tht = False
            for pad in fp.Pads():
                ppos = pad.GetPosition()
                dx = _pcbnew.ToMM(ppos.x) - fx
                dy = _pcbnew.ToMM(ppos.y) - fy
                net_name = pad.GetNetname() or ""
                is_tht = pad.GetAttribute() in (_pcbnew.PAD_ATTRIB_PTH, _pcbnew.PAD_ATTRIB_NPTH)
                if is_tht:
                    has_tht = True
                pads.append(PadInfo(dx=dx, dy=dy, net=net_name, is_tht=is_tht))
                half_w = _pcbnew.ToMM(pad.GetSize().x) / 2.0 + 0.25
                half_h = _pcbnew.ToMM(pad.GetSize().y) / 2.0 + 0.25
                rel_min_x = min(rel_min_x, dx - half_w)
                rel_min_y = min(rel_min_y, dy - half_h)
                rel_max_x = max(rel_max_x, dx + half_w)
                rel_max_y = max(rel_max_y, dy + half_h)
        finally:
            if abs(orig_rot) > 1e-3:
                fp.SetOrientationDegrees(orig_rot)

        out.append(
            FootprintInfo(
                ref=fp.GetReference(),
                x=fx,
                y=fy,
                rotation=orig_rot,
                layer=layer,
                rel_min_x=rel_min_x,
                rel_min_y=rel_min_y,
                rel_max_x=rel_max_x,
                rel_max_y=rel_max_y,
                locked=locked,
                has_tht=has_tht,
                pads=pads,
            )
        )
    return out


def apply_arrangement_to_board(
    board: Any,
    result: ArrangementResult,
    clear_tracks: bool = True,
    ensure_outline: bool = True,
) -> int:
    """Apply arranged coordinates onto *board* on the wx main thread.

    Returns the number of moved footprints.
    """
    import pcbnew as _pcbnew

    if clear_tracks:
        for track in list(board.GetTracks()):
            board.Delete(track)

    moved = 0
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        if ref in result.placements and not fp.IsLocked():
            nx, ny, nrot = result.placements[ref]
            fp.SetPosition(_pcbnew.VECTOR2I(_pcbnew.FromMM(nx), _pcbnew.FromMM(ny)))
            fp.SetOrientationDegrees(nrot)
            moved += 1

    if ensure_outline and (result.outline_updated or extract_board_bounds(board) is None):
        for item in list(board.GetDrawings()):
            if item.GetLayer() == _pcbnew.Edge_Cuts:
                board.Delete(item)
        min_x, min_y, max_x, max_y = result.board_outline
        rect = _pcbnew.PCB_SHAPE(board)
        rect.SetShape(_pcbnew.SHAPE_T_RECT)
        rect.SetLayer(_pcbnew.Edge_Cuts)
        rect.SetWidth(_pcbnew.FromMM(0.1))
        rect.SetStart(_pcbnew.VECTOR2I(_pcbnew.FromMM(min_x), _pcbnew.FromMM(min_y)))
        rect.SetEnd(_pcbnew.VECTOR2I(_pcbnew.FromMM(max_x), _pcbnew.FromMM(max_y)))
        board.Add(rect)

    board_path = board.GetFileName()
    if board_path:
        _pcbnew.SaveBoard(board_path, board)
    try:
        _pcbnew.Refresh()
    except Exception:
        pass
    return moved
