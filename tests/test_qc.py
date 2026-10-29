import numpy as np
import pytest
from shapes import HEAD_UP_AFFINE, capsule, ct_like, fork, straight_vessel

from conductor.benchmark import add_gap, add_occlusion, add_stray_piece, make_case, remove_branch
from conductor.core.anatomy import AnatomyMap
from conductor.core.qc import QCReport, check_mask

ISO = (1.0, 1.0, 1.0)


def rng(seed=0):
    return np.random.default_rng(seed)


def dist(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def test_clean_vessel_has_no_findings():
    ref = straight_vessel()
    report = check_mask(ref, ISO, image=ct_like(ref))
    assert report.n_pieces == 1 and report.findings == []
    assert report.vessel_median_hu > 300


def test_empty_mask():
    assert check_mask(np.zeros((5, 5, 5), bool), ISO).findings == []


def test_gap_is_found_and_called_a_gap():
    ref = straight_vessel()
    broken, fault = add_gap(ref, ISO, 4.0, rng())
    report = check_mask(broken, ISO, image=ct_like(ref))  # CT still bright across the gap
    [f] = report.findings
    assert f.kind == "gap" and f.action == "bridge"
    assert dist(f.location_vox, fault.center_vox) < 5
    assert 2.0 <= f.size_mm <= 6.0
    assert f.evidence["gap_median_hu"] > 0.5 * f.evidence["nearby_vessel_hu"]


def test_occlusion_is_called_an_occlusion():
    ref = straight_vessel()
    broken, ct, fault = add_occlusion(ref, ct_like(ref), ISO, 6.0, rng())
    [f] = check_mask(broken, ISO, image=ct).findings
    assert f.kind == "occlusion" and "do not bridge" in f.action
    assert f.evidence["gap_median_hu"] < 100
    assert dist(f.location_vox, fault.center_vox) < 6


def test_stray_blob_is_found_as_stray():
    ref = straight_vessel()
    broken, fault = add_stray_piece(ref, ISO, rng(), radius_mm=2.5)
    [f] = check_mask(broken, ISO, image=ct_like(ref)).findings  # blob sits on dark tissue
    assert f.kind == "stray_piece" and f.action == "delete"
    assert dist(f.location_vox, fault.center_vox) <= 1.5


def test_without_ct_small_pieces_are_strays_and_breaks_are_gaps():
    ref = straight_vessel()
    broken, _ = add_stray_piece(ref, ISO, rng(), radius_mm=2.0)
    broken, _ = add_gap(broken, ISO, 4.0, rng(1), avoid=[])
    kinds = sorted(f.kind for f in check_mask(broken, ISO).findings)
    assert kinds == ["gap", "stray_piece"]


def test_gap_and_occlusion_on_one_vessel_are_told_apart():
    ref = straight_vessel()
    plan = [{"kind": "gap", "length_mm": 3}, {"kind": "occlusion", "length_mm": 5}]
    broken, ct, key = make_case(ref, ISO, plan, seed=5, image=ct_like(ref))
    report = check_mask(broken, ISO, image=ct)
    assert sorted(f.kind for f in report.findings) == ["gap", "occlusion"]
    for fault in key.faults:
        [match] = [f for f in report.findings if f.kind == fault.kind]
        assert dist(match.location_vox, fault.center_vox) < 6


def neck_ct(mask):
    """Fake CT whose body fills the whole image, with an airway (trachea) down the middle at x = 40."""
    ct = ct_like(mask)
    ct[:, 30:33, 38:42] = -900.0
    return ct


def test_clean_fork_passes_the_anatomy_rule():
    whole, _, _ = fork()
    report = check_mask(whole, ISO, image=neck_ct(whole), affine=HEAD_UP_AFFINE, paired_top_branches=True)
    assert report.findings == []


def test_missing_branch_is_found_on_the_correct_side():
    whole, _, high_x = fork()
    broken, fault = remove_branch(whole, ISO, rng(), target=high_x)
    report = check_mask(broken, ISO, image=neck_ct(whole), affine=HEAD_UP_AFFINE, paired_top_branches=True)
    [f] = report.findings
    assert f.kind == "missing_branch"
    assert f.evidence["midline_from"] == "airway"  # body fills the image, so its outline can't be used
    assert f.evidence["missing_side"] == "left"  # high x = patient's left with this affine
    assert f.evidence["height_difference_mm"] > 35
    assert f.location_vox[2] > 40  # mirrored onto the side where the branch is missing
    assert dist(f.location_vox, fault.center_vox) < 20


def test_cut_right_at_a_branch_is_still_joined_across_the_cut():
    # Cut the fork's left prong just above the split: the stump left on the trunk is too short to
    # have a centerline tip of its own, so the fragment's tip must land on the trunk's centerline.
    whole, low_x, _ = fork()
    broken = whole.copy()
    broken[48:51] &= ~low_x[48:51]  # 3-voxel cut in the low-x prong, ~8 voxels above the split
    findings = check_mask(broken, ISO, image=neck_ct(whole)).findings
    assert [f.kind for f in findings] == ["gap"]
    assert dist(findings[0].location_vox, (49, 20, 35)) < 8


@pytest.mark.parametrize("seed", range(5))
def test_break_next_to_a_parallel_vessel_is_placed_at_the_cut(seed):
    # Two parallel vessels 4 voxels apart, joined at the bottom, ending at the same height. Cut one:
    # its upper fragment is closer to the other vessel's wall (4 voxels) than to its own stump, and
    # its top tip sits right beside the other vessel's top tip. The break must still be at the cut.
    shape = (100, 40, 50)
    a = capsule(shape, (5, 20, 15), (94, 20, 15), 3.0)
    b = capsule(shape, (5, 20, 25), (94, 20, 25), 2.0)
    tree = a | b | capsule(shape, (8, 20, 15), (8, 20, 25), 2.0)
    target = a.copy()
    target[:20] = False
    broken, fault = add_gap(tree, ISO, 4.0, rng(seed), target=target)
    findings = check_mask(broken, ISO, image=ct_like(tree)).findings
    assert [f.kind for f in findings] == ["gap"]
    assert dist(findings[0].location_vox, fault.center_vox) < 6


# --- with an anatomy map (rules v4) ---


def test_bright_blob_inside_a_vein_is_a_stray_only_with_anatomy():
    artery = straight_vessel()
    vein = capsule(artery.shape, (30, 20, 30), (70, 20, 30), 3.0)
    blob = capsule(artery.shape, (50, 20, 30), (52, 20, 30), 2.0)  # a bit of the vein in the mask
    mask = artery | blob
    ct = 40.0 + 310.0 * (artery | vein)  # the vein is as bright as the artery
    labels = np.zeros(artery.shape, np.int16)
    labels[artery], labels[vein] = 1, 2
    anatomy = AnatomyMap({"t": labels}, {"t": {1: "common_carotid_artery_left", 2: "internal_jugular_vein_left"}})

    without = check_mask(mask, ISO, image=ct).findings
    [f] = without  # HU alone: the bright blob looks like a cut-off piece of artery, i.e. a break
    assert f.kind in ("gap", "occlusion")
    with_anatomy = check_mask(mask, ISO, image=ct, anatomy=anatomy).findings
    assert [f.kind for f in with_anatomy] == ["stray_piece"]
    assert with_anatomy[0].evidence["decided_by"] == "anatomy"


def fork_anatomy(whole, low_x, high_x):
    labels = np.zeros(whole.shape, np.int16)
    labels[whole] = 1
    labels[low_x], labels[high_x] = 2, 3
    return AnatomyMap({"t": labels}, {"t": {1: "brachiocephalic_trunk", 2: "common_carotid_artery_right",
                                            3: "common_carotid_artery_left"}})


CCAS = ["common_carotid_artery_right", "common_carotid_artery_left"]


def test_missing_branch_from_anatomy_is_placed_on_the_branch():
    whole, low_x, high_x = fork()
    anatomy = fork_anatomy(whole, low_x, high_x)
    assert check_mask(whole, ISO, anatomy=anatomy, expected_arteries=CCAS).findings == []
    broken, fault = remove_branch(whole, ISO, rng(), target=high_x)
    [f] = check_mask(broken, ISO, anatomy=anatomy, expected_arteries=CCAS).findings
    assert f.kind == "missing_branch" and f.evidence["structure"] == "common_carotid_artery_left"
    assert high_x[f.location_vox]  # right on the missing branch


def test_gap_is_sampled_along_the_anatomy_artery():
    ref = straight_vessel()
    broken, fault = add_gap(ref, ISO, 4.0, rng())
    labels = ref.astype(np.int16)
    anatomy = AnatomyMap({"t": labels}, {"t": {1: "common_carotid_artery_left"}})
    [f] = check_mask(broken, ISO, image=ct_like(ref), anatomy=anatomy).findings
    assert f.kind == "gap" and f.evidence["gap_hu_sampled"] == "anatomy artery in the gap"
    assert f.evidence["anatomy_artery_voxels_in_gap"] > 0


def test_occlusion_stays_an_occlusion_even_if_anatomy_draws_the_artery_through_it():
    ref = straight_vessel()
    broken, ct, fault = add_occlusion(ref, ct_like(ref), ISO, 6.0, rng())
    anatomy = AnatomyMap({"t": ref.astype(np.int16)}, {"t": {1: "common_carotid_artery_left"}})
    [f] = check_mask(broken, ISO, image=ct, anatomy=anatomy).findings
    assert f.kind == "occlusion"  # the decision is still made by the CT, not by the anatomy model


def test_report_round_trips_through_a_dict():
    ref = straight_vessel()
    broken, _ = add_gap(ref, ISO, 4.0, rng())
    report = check_mask(broken, ISO, image=ct_like(ref))
    assert QCReport.from_dict(report.to_dict()) == report


# --- v4.1: scan edges, paths through other tissue, partly missing arteries ---


def test_ends_cut_off_by_the_edge_of_the_scan_are_not_joined():
    # Two vessels that come closer together toward the head and run off the top of the image (the
    # scan stops, the vessels don't). One has a long break. Its upper piece's top end sits close to the
    # other vessel's top end at the image edge; joining those would be wrong: neither is a real end.
    shape = (100, 40, 40)
    a = capsule(shape, (5, 20, 15), (110, 20, 15), 2.0)
    b = capsule(shape, (5, 20, 32), (110, 20, 20), 2.0)
    tree = a | b | capsule(shape, (6, 20, 15), (6, 20, 32), 2.0)
    broken = tree.copy()
    broken[30:50] &= ~a[30:50]
    findings = check_mask(broken, ISO, image=ct_like(tree)).findings
    assert [f.kind for f in findings] == ["gap"]
    assert dist(findings[0].location_vox, (40, 20, 15)) < 6


def test_with_anatomy_a_jump_through_other_tissue_costs_more():
    from conductor.core.qc import _tip_to_tip

    tip, out = np.array([[10, 10, 10]]), np.array([[1.0, 0, 0]])
    near_other = np.array([16, 14, 10])  # 7.2 voxels away, on a neighbouring vessel
    far_same = np.array([20, 10, 10])  # 10 voxels away, straight ahead
    others = np.array([near_other, far_same])
    others_out = np.array([[-0.83, -0.55, 0], [-1.0, 0, 0]])
    _, _, chosen = _tip_to_tip(tip, out, others, others_out, np.ones(3))
    assert tuple(chosen) == tuple(near_other)  # by distance and direction alone
    path_ok = np.zeros((30, 30, 30), bool)
    path_ok[10:21, 9:12, 9:12] = True  # the artery (per the anatomy map) runs straight ahead
    _, _, chosen = _tip_to_tip(tip, out, others, others_out, np.ones(3), path_ok)
    assert tuple(chosen) == tuple(far_same)


def test_partly_missing_artery_is_found_by_its_missing_length():
    whole, low_x, high_x = fork()
    anatomy = fork_anatomy(whole, low_x, high_x)
    top = np.zeros_like(whole)
    top[68:] = True
    broken = whole & ~(high_x & top)  # the top ~30 mm of the left branch; most of it is still there
    [f] = check_mask(broken, ISO, anatomy=anatomy, expected_arteries=CCAS).findings
    assert f.kind == "missing_branch" and f.evidence["share_in_mask"] > 0.5
    assert f.evidence["missing_length_mm"] >= 20 and (high_x & top)[f.location_vox]


def test_long_break_between_two_pieces_is_not_also_a_missing_branch():
    ref = straight_vessel()
    broken = ref.copy()
    broken[25:75] = False  # 50 mm: longer than the missing-branch length, but both ends are in the mask
    anatomy = AnatomyMap({"t": ref.astype(np.int16)}, {"t": {1: "common_carotid_artery_left"}})
    findings = check_mask(broken, ISO, image=ct_like(ref), anatomy=anatomy,
                          expected_arteries=["common_carotid_artery_left"]).findings
    assert [f.kind for f in findings] == ["gap"]


def test_bright_blob_inside_a_gland_is_a_stray_with_anatomy():
    # The thyroid takes up contrast and can be as bright as the artery. A blob in it is not artery.
    artery = straight_vessel()
    gland = capsule(artery.shape, (45, 20, 30), (58, 20, 30), 4.0)
    blob = capsule(artery.shape, (50, 20, 30), (52, 20, 30), 2.0)
    ct = 40.0 + 310.0 * (artery | gland)
    labels = np.zeros(artery.shape, np.int16)
    labels[artery], labels[gland] = 1, 2
    anatomy = AnatomyMap({"t": labels}, {"t": {1: "common_carotid_artery_left", 2: "thyroid_gland"}})
    [f] = check_mask(artery | blob, ISO, image=ct, anatomy=anatomy).findings
    assert f.kind == "stray_piece" and f.evidence["decided_by"] == "anatomy"


# --- doubts: how sure each finding is ---


def test_clear_cut_findings_are_sure():
    ref = straight_vessel()
    plan = [{"kind": "gap", "length_mm": 4}, {"kind": "occlusion", "length_mm": 6}, {"kind": "stray_piece"}]
    broken, ct, _ = make_case(ref, ISO, plan, seed=5, image=ct_like(ref))
    findings = check_mask(broken, ISO, image=ct).findings
    assert sorted(f.kind for f in findings) == ["gap", "occlusion", "stray_piece"]
    assert all(f.sure for f in findings), [f.doubts for f in findings]


def test_break_that_is_half_dark_is_unsure():
    ref = straight_vessel()
    broken, ct, fault = add_occlusion(ref, ct_like(ref), ISO, 6.0, rng(), dim_hu=190)  # ~0.5x the vessel
    [f] = check_mask(broken, ISO, image=ct).findings
    assert not f.sure and "close to the 0.5 cutoff" in f.doubts[0]


def test_long_break_is_unsure_even_when_bright():
    ref = straight_vessel()
    broken = ref.copy()
    broken[40:60] = False  # 20 mm
    [f] = check_mask(broken, ISO, image=ct_like(ref)).findings
    assert f.kind == "gap" and any("long break" in d for d in f.doubts)


def test_without_ct_every_call_is_unsure():
    ref = straight_vessel()
    broken, _ = add_stray_piece(ref, ISO, rng(), radius_mm=2.0)
    broken, _ = add_gap(broken, ISO, 4.0, rng(1), avoid=[])
    findings = check_mask(broken, ISO).findings
    assert len(findings) == 2 and not any(f.sure for f in findings)


def test_missing_branch_from_the_pairing_rule_is_unsure():
    whole, _, high_x = fork()
    broken, _ = remove_branch(whole, ISO, rng(), target=high_x)
    [f] = check_mask(broken, ISO, image=neck_ct(whole), affine=HEAD_UP_AFFINE, paired_top_branches=True).findings
    assert f.kind == "missing_branch" and "mirrored" in f.doubts[0]


def test_missing_branch_from_anatomy_is_sure_when_long():
    whole, low_x, high_x = fork()
    broken, _ = remove_branch(whole, ISO, rng(), target=high_x)
    [f] = check_mask(broken, ISO, anatomy=fork_anatomy(whole, low_x, high_x), expected_arteries=CCAS).findings
    assert f.sure


def test_doubts_survive_a_round_trip_and_old_reports_still_load():
    ref = straight_vessel()
    broken = ref.copy()
    broken[40:60] = False
    report = check_mask(broken, ISO, image=ct_like(ref))
    assert QCReport.from_dict(report.to_dict()) == report
    old = report.to_dict()
    for f in old["findings"]:
        del f["doubts"]  # reports saved before doubts existed
    assert QCReport.from_dict(old).findings[0].sure


def test_break_sampled_on_few_anatomy_voxels_is_unsure():
    ref = straight_vessel()
    broken, fault = add_gap(ref, ISO, 6.0, rng())
    labels = (ref & broken).astype(np.int16)  # the anatomy map has the vessel, but in the break ...
    labels[tuple(np.argwhere(ref & ~broken)[:5].T)] = 1  # ... only 5 voxels (it sits off the vessel there)
    anatomy = AnatomyMap({"t": labels}, {"t": {1: "common_carotid_artery_left"}})
    [f] = check_mask(broken, ISO, image=ct_like(ref), anatomy=anatomy).findings
    assert any("anatomy voxels" in d for d in f.doubts), f.doubts
    full_map = AnatomyMap({"t": ref.astype(np.int16)}, {"t": {1: "common_carotid_artery_left"}})
    [g] = check_mask(broken, ISO, image=ct_like(ref), anatomy=full_map).findings
    assert not any("anatomy voxels" in d for d in g.doubts)  # the map covers the whole break
