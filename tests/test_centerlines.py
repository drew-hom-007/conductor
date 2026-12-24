import base64
import struct
import xml.etree.ElementTree as ET

import numpy as np
from shapes import capsule, ct_like, fork, straight_vessel

from conductor.agent import scripted_agent
from conductor.benchmark import add_occlusion, make_case
from conductor.benchmark.centerline_score import reference_tree, score_tree
from conductor.core.anatomy import AnatomyMap
from conductor.core.centerline_tree import (BRIDGED, MEASURED, OCCLUSION_END, CenterlineTree, extract_tree,
                                            write_vtp)
from conductor.core.repair import bridge
from conductor.pipeline import PARTIAL, PASS, REFUSE, Case, CenterlineStage, Pipeline, QCStage, RepairStage
from conductor.profile import Profile

ISO = (1.0, 1.0, 1.0)
BARE = Profile(name="bare", description="", tree=["t"], expected_arteries=[], fault_targets=[])


def test_a_straight_tube_gives_one_segment_with_its_length_and_radius():
    t = extract_tree(straight_vessel(radius=3.0), ISO)
    assert [n.kind for n in t.nodes] == ["tip", "tip"] and len(t.segments) == 1
    s = t.segments[0]
    assert 85 <= s.length_mm <= 95 and 2.5 <= np.median(s.radius_mm) <= 3.7
    assert set(s.tags) == {MEASURED}
    steps = np.linalg.norm(np.diff(np.asarray(s.points_vox), axis=0), axis=1)
    assert steps.max() < 2.0  # points are in order along the vessel


def test_a_fork_gives_three_segments_meeting_at_one_junction():
    t = extract_tree(fork()[0], ISO)
    junctions = [n for n in t.nodes if n.kind == "junction"]
    assert len(junctions) == 1 and len(t.segments) == 3
    assert all(junctions[0].id in (s.start, s.end) for s in t.segments)


def test_a_bump_on_the_wall_is_pruned_as_a_spur_but_a_real_branch_is_kept():
    tube = straight_vessel(radius=4.0)
    bumpy = tube | capsule(tube.shape, (50, 20, 20), (50, 20, 26), 2.0)  # 2 mm past the wall: a bump
    assert len(extract_tree(bumpy, ISO).segments) == 1
    assert len(extract_tree(fork()[0], ISO).segments) == 3


def test_points_in_a_bridged_stretch_are_tagged_bridged():
    ref = straight_vessel()
    broken = ref.copy()
    broken[45:52] = False
    repaired, _ = bridge(broken, ISO, np.array([44, 20, 20]), np.array([52, 20, 20]))
    t = extract_tree(repaired, ISO, added=repaired & ~broken)
    pts, _, tags = t.points()
    bridged = pts[[x == BRIDGED for x in tags]]
    assert len(bridged) and bridged[:, 0].min() >= 44 and bridged[:, 0].max() <= 52
    assert 5 <= t.bridged_mm <= 10


def test_the_tree_stops_at_a_possible_occlusion_and_says_so():
    ref = straight_vessel()
    broken, ct, _ = add_occlusion(ref, ct_like(ref), ISO, 6.0, np.random.default_rng(0))
    r = Pipeline([QCStage(), RepairStage(scripted_agent), CenterlineStage()], BARE).run(Case("c", broken, ISO, ct=ct))
    assert r.decision in ("standard", "possible_occlusion") and r.status == PARTIAL  # QC is sure here
    assert [s.status for s in r.stages] == [PASS, PARTIAL, PARTIAL]
    assert r.tree.pieces == 2 and sum(n.tag == OCCLUSION_END for n in r.tree.nodes) == 2  # both ends
    assert any("possible occlusion left open" in x for x in r.reasons)


def test_a_clean_repair_passes_and_a_still_broken_tree_is_refused():
    ref = straight_vessel()
    broken, ct, _ = make_case(ref, ISO, [{"kind": "gap", "length_mm": 4}], seed=1, image=ct_like(ref))
    r = Pipeline([QCStage(), RepairStage(scripted_agent), CenterlineStage()], BARE).run(Case("c", broken, ISO, ct=ct))
    assert r.status == PASS and r.tree.pieces == 1 and r.tree.bridged_mm > 0
    from conductor.pipeline import Context
    from conductor.audit import AuditLog

    ctx = Context(case=Case("c", broken, ISO), profile=BARE, audit=AuditLog(None), mask=broken)
    assert CenterlineStage().run(ctx).status == REFUSE  # 2 pieces, no occlusion to explain it


def test_an_expected_artery_without_a_centerline_makes_the_result_partial():
    whole, right, left = fork()
    labels = np.where(right, 1, np.where(left, 2, 0)).astype(np.int16)
    anatomy = AnatomyMap({"t": labels}, {"t": {1: "common_carotid_artery_right", 2: "common_carotid_artery_left"}})
    prof = Profile(name="p", description="", tree=["common_carotid_artery_right", "common_carotid_artery_left"],
                   expected_arteries=["common_carotid_artery_right", "common_carotid_artery_left"], fault_targets=[])
    from conductor.pipeline import Context
    from conductor.audit import AuditLog

    no_left = whole & ~left
    ctx = Context(case=Case("c", no_left, ISO, anatomy=anatomy), profile=prof, audit=AuditLog(None), mask=no_left)
    r = CenterlineStage().run(ctx)
    assert r.status == PARTIAL and r.reasons == ["no centerline in common_carotid_artery_left"]
    names = {s.name for s in ctx.tree.segments}
    assert "common_carotid_artery_right" in names


def test_the_tree_survives_a_round_trip_and_writes_a_valid_vtp(tmp_path):
    t = extract_tree(fork()[0], ISO, affine=np.diag([1.5, 1.5, 1.5, 1.0]))
    d = t.to_dict()
    assert CenterlineTree.from_dict(d).to_dict() == d
    path = tmp_path / "t.vtp"
    write_vtp(t, path)
    root = ET.parse(path).getroot()
    piece = root.find("PolyData/Piece")
    n_pts, n_lines = int(piece.get("NumberOfPoints")), int(piece.get("NumberOfLines"))
    assert n_pts == len(t.points()[0]) and n_lines == 3
    arrays = {a.get("Name"): a for a in root.iter("DataArray")}
    raw = base64.b64decode(arrays["Points"].text)
    (nbytes,) = struct.unpack("<I", raw[:4])
    xyz = np.frombuffer(raw[4:4 + nbytes], "<f4").reshape(-1, 3)
    assert np.allclose(xyz, t.points()[0] * 1.5)  # scanner mm through the affine
    radius = np.frombuffer(base64.b64decode(arrays["Radius"].text)[4:], "<f4")
    assert len(radius) == n_pts and radius.min() > 0


def test_the_scorer_rewards_a_tagged_bridge_and_flags_a_tree_through_an_occlusion():
    ref = straight_vessel()
    broken, ct, key = make_case(ref, ISO, [{"kind": "gap", "length_mm": 6}], seed=3, image=ct_like(ref))
    rtree, occluded, removed = reference_tree(ref, broken, key)
    good = extract_tree(ref, ISO, added=ref & ~broken)
    s = score_tree(good, rtree, key, occluded, removed)
    assert s["recall"] >= 0.98 and [(f["fault"], f["result"]) for f in s["faults"]] == [("gap", "tagged")]
    assert score_tree(extract_tree(broken, ISO), rtree, key, occluded, removed)["faults"][0]["result"] == "open"

    obroken, oct_, okey = make_case(ref, ISO, [{"kind": "occlusion", "length_mm": 6}], seed=3, image=ct_like(ref))
    rtree, occluded, removed = reference_tree(ref, obroken, okey)
    filled = score_tree(extract_tree(ref, ISO), rtree, okey, occluded, removed)
    assert [(f["fault"], f["result"]) for f in filled["faults"]] == [("occlusion", "runs through")]
    assert filled["precision"] < 1.0
