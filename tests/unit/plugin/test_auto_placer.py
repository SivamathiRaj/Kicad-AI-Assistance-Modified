"""Tests for design-rule-aware PCB auto-arrangement in kicad_plugin.auto_placer."""

import json

from kicad_plugin.auto_placer import (
    DesignRules,
    FootprintInfo,
    PadInfo,
    _boxes_overlap,
    arrange_components,
    read_design_rules,
)


def _fp(
    ref: str,
    x: float,
    y: float,
    w: float = 4.0,
    h: float = 4.0,
    nets: list[tuple[float, float, str]] | None = None,
    locked: bool = False,
) -> FootprintInfo:
    pads = [PadInfo(dx=dx, dy=dy, net=net) for dx, dy, net in (nets or [])]
    return FootprintInfo(
        ref=ref,
        x=x,
        y=y,
        rotation=0.0,
        layer="F.Cu",
        rel_min_x=-w / 2.0,
        rel_min_y=-h / 2.0,
        rel_max_x=w / 2.0,
        rel_max_y=h / 2.0,
        locked=locked,
        pads=pads,
    )


class TestReadDesignRules:
    def test_reads_kicad_pro_rules_and_default_netclass(self, tmp_path):
        pro = tmp_path / "demo.kicad_pro"
        pcb = tmp_path / "demo.kicad_pcb"
        pcb.write_text("(kicad_pcb)", encoding="utf-8")
        pro.write_text(
            json.dumps(
                {
                    "board": {
                        "design_settings": {
                            "rules": {
                                "min_clearance": 0.15,
                                "min_copper_edge_clearance": 0.6,
                                "min_track_width": 0.25,
                                "min_hole_clearance": 0.3,
                            }
                        }
                    },
                    "net_settings": {
                        "classes": [{"name": "Default", "clearance": 0.22, "track_width": 0.3}]
                    },
                }
            ),
            encoding="utf-8",
        )
        dr = read_design_rules(str(pcb))
        assert dr.min_clearance == 0.22
        assert dr.copper_edge_clearance == 0.6
        assert dr.min_track_width == 0.3
        assert dr.hole_clearance == 0.3
        assert dr.courtyard_gap_mm == 2.0


class TestArrangeComponents:
    def test_eliminates_overlaps_and_reduces_wirelength(self):
        # Two overlapping diodes far from their connected IC
        u1 = _fp("U1", 10.0, 10.0, 8.0, 8.0, [(-3.0, 0.0, "N1"), (3.0, 0.0, "N2")])
        d1 = _fp("D1", 90.0, 90.0, 4.0, 2.0, [(-1.5, 0.0, "N1"), (1.5, 0.0, "N3")])
        d2 = _fp("D2", 90.5, 90.5, 4.0, 2.0, [(-1.5, 0.0, "N2"), (1.5, 0.0, "N3")])
        rules = DesignRules(min_clearance=0.2, copper_edge_clearance=0.5)

        res = arrange_components([u1, d1, d2], rules, grid_mm=0.5)

        assert res.collision_count == 0
        assert res.hpwl_after < res.hpwl_before
        gap = rules.courtyard_gap_mm
        fps = [u1, d1, d2]
        for i, a in enumerate(fps):
            ax, ay, arot = res.placements[a.ref]
            box_a = a.bbox_at(ax, ay, gap, arot)
            for b in fps[i + 1 :]:
                bx, by, brot = res.placements[b.ref]
                assert not _boxes_overlap(box_a, b.bbox_at(bx, by, gap, brot))

    def test_expands_undersized_outline_and_keeps_all_parts_inside(self):
        # Undersized 20x20 mm outline for 3 large components
        r1 = _fp("R1", 50.0, 80.0, 18.0, 5.0, [(-7.5, 0.0, "VCC"), (7.5, 0.0, "N1")])
        r2 = _fp("R2", 50.0, 85.0, 18.0, 5.0, [(-7.5, 0.0, "N1"), (7.5, 0.0, "N2")])
        c1 = _fp("C1", 50.0, 90.0, 10.5, 10.5, [(-2.5, 0.0, "N2"), (2.5, 0.0, "GND")])
        rules = DesignRules(min_clearance=0.2, copper_edge_clearance=0.5)
        tiny_outline = (40.0, 80.0, 60.0, 100.0)

        res = arrange_components(
            [r1, r2, c1],
            rules,
            board_bounds=tiny_outline,
            grid_mm=0.5,
            resize_outline_if_needed=True,
        )

        assert res.collision_count == 0
        assert res.outline_updated is True
        ox1, oy1, ox2, oy2 = res.board_outline
        for fp in (r1, r2, c1):
            fx, fy, frot = res.placements[fp.ref]
            b = fp.bbox_at(fx, fy, 0.0, frot)
            assert b[0] >= ox1 + rules.copper_edge_clearance - 1e-6
            assert b[1] >= oy1 + rules.copper_edge_clearance - 1e-6
            assert b[2] <= ox2 - rules.copper_edge_clearance + 1e-6
            assert b[3] <= oy2 - rules.copper_edge_clearance + 1e-6

    def test_respects_locked_footprints_and_board_bounds(self):
        u1 = _fp("U1", 50.0, 50.0, 8.0, 8.0, [(0.0, 0.0, "SIG")], locked=True)
        r1 = _fp("R1", 50.0, 50.0, 6.0, 3.0, [(0.0, 0.0, "SIG")])
        rules = DesignRules(min_clearance=0.25, copper_edge_clearance=0.5)
        bounds = (30.0, 30.0, 70.0, 70.0)

        res = arrange_components([u1, r1], rules, board_bounds=bounds, grid_mm=0.5)

        assert res.placements["U1"] == (50.0, 50.0, 0.0)
        assert res.collision_count == 0
        rx, ry, rrot = res.placements["R1"]
        box = r1.bbox_at(rx, ry, 0.0, rrot)
        assert box[0] >= bounds[0] + rules.copper_edge_clearance - 1e-6
        assert box[1] >= bounds[1] + rules.copper_edge_clearance - 1e-6
        assert box[2] <= bounds[2] - rules.copper_edge_clearance + 1e-6
        assert box[3] <= bounds[3] - rules.copper_edge_clearance + 1e-6
