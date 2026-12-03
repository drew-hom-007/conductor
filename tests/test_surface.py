import xml.etree.ElementTree as ET

import numpy as np
import pytest
from shapes import HEAD_UP_AFFINE, capsule, fork, straight_vessel

from conductor.audit import AuditLog
from conductor.core.anatomy import AnatomyMap
from conductor.core.centerline_tree import extract_tree
from conductor.core.surface import (CLOSED_END, INLET, LEFT_OUT, WALL, build_surface, mask_loops, read_stl,
                                    region_mask, write_surface)
from conductor.pipeline import PARTIAL, PASS, REFUSE, Case, CenterlineStage, Context, MeshStage
from conductor.profile import Profile

ISO = (1.0, 1.0, 1.0)
BARE = Profile(name="bare", description="", tree=["t"], expected_arteries=[], fault_targets=[])


def _surface(mask, affine=None, **kw):
    return build_surface(mask, ISO, extract_tree(mask, ISO, affine=affine), affine=affine, **kw)


def test_a_straight_tube_gives_a_closed_tube_with_two_flat_ends_as_wide_as_the_vessel():
    tube = straight_vessel(radius=3.0)
    s = _surface(tube)
    k = s.checks
    assert k["status"] == "ok" and k["closed"] and k["nonmanifold_edges"] == 0 and k["euler"] == 2
    assert 0.95 <= k["vol_vs_mask"] <= 1.05
    true_d = 2 * np.sqrt(tube[50].sum() / np.pi)  # the voxel disc's own width
    cut = [e for e in s.ends if e.face_id]
    assert len(cut) == 2 and {e.zone for e in cut} == {"inlet", "outlet_end1"}
    for e in cut:
        assert e.caps == 1 and e.cap_flat_mm < 1e-3
        assert abs(e.cap_d_mm - true_d) < 0.1 * true_d


def test_the_ends_are_cut_across_the_vessel_and_named_by_the_artery():
    whole, _, _ = fork()
    labels = whole.astype(np.int16)
    labels[:, :, 41:] *= 2  # the high-x side (patient's left with HEAD_UP_AFFINE) gets its own label
    anatomy = AnatomyMap({"t": labels}, {"t": {1: "common_carotid_artery_right", 2: "common_carotid_artery_left"}})
    tree = extract_tree(whole, ISO, anatomy=anatomy, affine=HEAD_UP_AFFINE)
    s = build_surface(whole, ISO, tree, affine=HEAD_UP_AFFINE)
    assert s.checks["status"] == "ok"
    zones = s.zones()
    assert zones[WALL] == "wall" and zones[INLET] == "inlet"
    assert {"outlet_common_carotid_artery_right", "outlet_common_carotid_artery_left"} <= set(zones.values())
    middle = s.vertices.mean(axis=0)
    for e in (e for e in s.ends if e.face_id):
        assert np.dot(e.normal, np.subtract(e.center, middle)) > 0  # each normal points out of the vessel
    # each cap's own triangles face the way its normal says (the surface faces outward)
    for e in (e for e in s.ends if e.face_id):
        tri = s.vertices[s.faces[s.face_id == e.face_id]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(axis=0)
        assert np.dot(n, e.normal) > 0


def test_the_widest_end_is_the_inlet_unless_told_otherwise():
    shape = (100, 40, 40)
    cone = capsule(shape, (5, 20, 20), (50, 20, 20), 5.0) | capsule(shape, (50, 20, 20), (94, 20, 20), 2.5)
    s = _surface(cone)
    inlet = next(e for e in s.ends if e.zone == "inlet")
    assert inlet.center[0] < 50  # the wide end
    other = next(e for e in s.ends if e.zone != "inlet" and e.face_id)
    s2 = _surface(cone, inlet=other.node)
    assert next(e for e in s2.ends if e.zone == "inlet").center[0] > 50


def test_an_end_at_a_possible_occlusion_is_left_closed_not_cut():
    whole, _, _ = fork()
    tip = (90, 20, 65)
    tree = extract_tree(whole, ISO, occlusions=[tip])
    s = build_surface(whole, ISO, tree)
    closed = [e for e in s.ends if e.kind == CLOSED_END]
    assert len(closed) == 1 and closed[0].face_id == 0
    assert s.checks["status"] == "ok" and s.checks["open_ends"] == 2 and s.checks["closed_ends"] == 1


def test_a_thin_join_is_widened_and_reported_as_a_neck():
    shape = (100, 40, 40)
    tube = capsule(shape, (5, 20, 20), (45, 20, 20), 3.0) | capsule(shape, (55, 20, 20), (94, 20, 20), 3.0)
    tube[44:57, 20, 20] = True  # a one-voxel thread between the two halves
    s = _surface(tube)
    assert s.checks["neck_mm"] > 0 and s.necks
    assert s.checks["closed"] and s.checks["status"] == "ok"
    assert all(44 <= p[0] <= 57 for p in s.necks)


def test_faces_in_bridged_vessel_are_marked():
    tube = straight_vessel()
    added = np.zeros_like(tube)
    added[45:52] = tube[45:52]
    s = _surface(tube, added=added)
    c = s.vertices[s.faces].mean(axis=1)
    assert s.bridged.any()
    assert c[s.bridged, 0].min() >= 43 and c[s.bridged, 0].max() <= 53
    assert 0 < s.checks["bridged_area_share"] < 0.2


def test_a_loop_in_the_vessel_is_refused_as_a_false_shortcut():
    shape = (100, 60, 40)
    loop = (capsule(shape, (10, 30, 20), (90, 30, 20), 3.0) | capsule(shape, (30, 30, 20), (30, 50, 20), 2.5)
            | capsule(shape, (70, 30, 20), (70, 50, 20), 2.5) | capsule(shape, (30, 50, 20), (70, 50, 20), 2.5))
    s = _surface(loop)
    assert s.checks["loops"] == 1 and "false shortcut" in s.checks["status"]
    assert mask_loops(loop) == 1 and mask_loops(straight_vessel()) == 0  # the loop is in the mask, not the grid
    case = Case("c", loop, ISO)
    ctx = Context(case=case, profile=BARE, audit=AuditLog(None, "c"), mask=loop)
    CenterlineStage().run(ctx)
    assert MeshStage().run(ctx).status == REFUSE


def test_a_piece_not_joined_to_the_tree_is_left_out_and_the_stage_says_so():
    tube = straight_vessel()
    stray = capsule(tube.shape, (50, 5, 5), (60, 5, 5), 1.5)
    mask = tube | stray
    case = Case("c", mask, ISO)
    ctx = Context(case=case, profile=BARE, audit=AuditLog(None, "c"), mask=mask)
    CenterlineStage().run(ctx)
    r = MeshStage().run(ctx)
    assert r.status == PARTIAL and any("left out" in x for x in r.reasons)
    assert any(e.kind == LEFT_OUT for e in ctx.surface.ends)
    assert ctx.surface.checks["closed"]


def test_the_mesh_stage_passes_a_clean_tube_and_reports_the_zones():
    tube = straight_vessel()
    case = Case("c", tube, ISO)
    ctx = Context(case=case, profile=BARE, audit=AuditLog(None, "c"), mask=tube)
    CenterlineStage().run(ctx)
    r = MeshStage().run(ctx)
    assert r.status == PASS and not r.reasons
    assert set(r.outputs["zones"]) == {"inlet", "outlet_end1"}


def test_a_region_is_cut_out_of_the_tree_and_meshed_on_its_own():
    whole, a, b = fork()
    labels = np.where(a, 1, np.where(b, 2, np.where(whole, 3, 0))).astype(np.int16)
    anatomy = AnatomyMap({"t": labels}, {"t": {1: "common_carotid_artery_right", 2: "common_carotid_artery_left",
                                               3: "brachiocephalic_trunk"}})
    part = region_mask(whole, anatomy, ["common_carotid_artery_left"])
    assert part.sum() < whole.sum() and not (part & a).any()
    case = Case("c", whole, ISO, affine=HEAD_UP_AFFINE, anatomy=anatomy)
    ctx = Context(case=case, profile=BARE, audit=AuditLog(None, "c"), mask=whole)
    CenterlineStage().run(ctx)
    r = MeshStage(region=["common_carotid_artery_left"]).run(ctx)
    assert r.status == PASS and r.outputs["open_ends"] == 2
    with pytest.raises(ValueError):
        region_mask(whole, anatomy, ["internal_carotid_artery_left"])


def test_written_files_read_back_as_the_same_closed_surface(tmp_path):
    s = _surface(fork()[0])
    files = write_surface(s, tmp_path / "case")
    names = {p.name for p in files}
    assert {"case.stl", "case_wall.stl", "case_inlet.stl", "case.vtp", "case_mesh.json"} <= names
    v, f = read_stl(tmp_path / "case.stl")
    assert len(f) == len(s.faces)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert (counts == 2).all()  # closed after the round trip (float32 corners still meet)
    parts = sum(len(read_stl(p)[1]) for p in files if p.suffix == ".stl" and p.name != "case.stl")
    assert parts == len(s.faces)  # the named faces add up to the whole surface
    root = ET.parse(tmp_path / "case.vtp").getroot()
    arrays = {a.get("Name") for a in root.iter("DataArray")}
    assert {"FaceID", "Bridged", "Points", "connectivity", "offsets"} <= arrays


def test_a_node_with_one_segment_is_an_end_even_if_the_tree_calls_it_a_junction():
    tube = straight_vessel()
    tree = extract_tree(tube, ISO)
    tree.nodes[tree.segments[0].start].kind = "junction"  # what is left when a spur next to the end is pruned
    s = build_surface(tube, ISO, tree)
    assert s.checks["open_ends"] == 2 and s.checks["status"] == "ok"


def test_a_little_loop_at_an_end_does_not_stop_it_being_an_end():
    from conductor.core.centerline_tree import Segment

    tube = straight_vessel()
    tree = extract_tree(tube, ISO)
    first = tree.segments[0]
    node = first.start
    tree.nodes[node].kind = "junction"
    p = first.points_vox[0]
    tree.segments.append(Segment(len(tree.segments), node, node, [p, p], [3.0, 3.0], ["measured"] * 2, 2.0, first.piece))
    s = build_surface(tube, ISO, tree)
    assert s.checks["open_ends"] == 2


def test_a_bridge_narrower_than_the_vessel_scores_below_zero_and_a_wider_one_above():
    from conductor.benchmark.case import AnswerKey
    from conductor.workflow.mesh import score_surface

    reference = straight_vessel(radius=4.0)
    key = AnswerKey(case_id="t", seed=0, spacing=ISO, faults=[])
    for radius, sign in ((3.0, -1), (5.0, +1)):
        mask = straight_vessel(radius=radius)
        added = np.zeros_like(mask)
        added[40:60] = mask[40:60]
        s = _surface(mask, added=added)
        d = score_surface(s, reference, reference, key, np.eye(4))["bridged_wall_signed_mm"]
        assert sign * d > 0.5, (radius, d)
