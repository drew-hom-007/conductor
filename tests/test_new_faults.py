import numpy as np
import pytest
from shapes import HEAD_UP_AFFINE, ct_like, fork, straight_vessel

from conductor.benchmark import make_case
from conductor.benchmark.faults import add_gap, swap_part, swap_sides, truncate_branch
from conductor.benchmark.score import repair_metrics, repair_outcome, score_case
from conductor.core import count_pieces
from conductor.core.anatomy import AnatomyMap
from conductor.core.qc import check_mask
from conductor.core.sides import check_sides

ISO = (1.0, 1.0, 1.0)


# --- truncated branch ---


def test_truncate_branch_removes_the_end_and_keeps_the_rest_attached():
    ref = straight_vessel()
    new, f = truncate_branch(ref, ISO, np.random.default_rng(0), length_mm=25.0)
    assert f.kind == "truncated_branch" and f.should_repair and f.pieces_delta == 0
    assert count_pieces(new) == 1 and f.voxels_changed == int((ref & ~new).sum()) > 0
    tip, end = (np.asarray(f.details[k]) for k in ("tip_vox", "new_end_vox"))
    assert 20 <= np.linalg.norm(tip - end) <= 30  # about 25 mm along a straight vessel
    assert not new[tuple(tip)] and new[tuple(end)]


def test_truncate_branch_refuses_when_too_little_would_be_left():
    with pytest.raises(ValueError, match="long enough"):
        truncate_branch(straight_vessel(), ISO, np.random.default_rng(0), length_mm=85.0)


def test_a_truncated_branch_is_found_by_qc_as_missing_and_scored_as_found():
    ref = straight_vessel()
    broken, ct, key = make_case(ref, ISO, [{"kind": "truncated_branch", "length_mm": 30.0}], seed=2,
                                image=ct_like(ref))
    anatomy = AnatomyMap({"t": ref.astype(np.int16)}, {"t": {1: "common_carotid_artery_left"}})
    report = check_mask(broken, ISO, image=ct, anatomy=anatomy, expected_arteries=["common_carotid_artery_left"])
    assert [f.kind for f in report.findings] == ["missing_branch"]
    [outcome] = score_case(key, report.findings).outcomes
    assert outcome["outcome"] == "found" and outcome["fault"] == "truncated_branch"


def test_a_repair_that_leaves_a_cut_short_branch_short_is_not_right():
    ref = straight_vessel()
    broken, _, key = make_case(ref, ISO, [{"kind": "truncated_branch", "length_mm": 30.0}], seed=2)
    untouched = repair_metrics(broken, broken, ref, key)
    assert untouched["branch_recovered"] == 0.0 and untouched["pieces_after"] == untouched["pieces_target"]
    assert repair_outcome(untouched, False, False, False) == "not fully fixed"
    restored = repair_metrics(ref, broken, ref, key)
    assert restored["branch_recovered"] == 1.0 and repair_outcome(restored, False, False, False) == "right"


# --- a gap at a branch's origin ---


def test_a_gap_can_be_put_right_at_the_origin_of_a_branch():
    whole, right, _ = fork()
    new, f = add_gap(whole, ISO, 4.0, np.random.default_rng(1), target=right, at_origin_mm=(0.0, 4.0))
    assert f.kind == "gap" and f.details["at_origin"] and f.details["origin_distance_mm"] <= 4.0 + 2.0 + 1.5
    assert count_pieces(new) == 2  # the branch is cut off from the trunk it leaves
    assert np.array_equal(new & ~right, whole & ~right)  # only the branch was touched


def test_an_origin_gap_needs_a_target():
    with pytest.raises(ValueError, match="needs a target"):
        add_gap(straight_vessel(), ISO, 4.0, np.random.default_rng(0), at_origin_mm=(0.0, 4.0))


# --- sides ---


def side_labels():
    whole, right, left = fork()
    labels = np.where(whole, 1, 0)
    labels[right] = 2
    labels[left] = 3
    return labels, right


def test_correct_sides_give_no_finding():
    labels, _ = side_labels()
    assert check_sides(labels, ISO, HEAD_UP_AFFINE) == []


def test_swapped_sides_are_found():
    labels, _ = side_labels()
    swapped, fault = swap_sides(labels, 2, 3)
    [f] = check_sides(swapped, ISO, HEAD_UP_AFFINE)
    assert f.kind == "side_swap" and f.evidence["whole"]


def test_part_of_a_vessel_labelled_with_the_other_side_is_found_where_it_is():
    labels, right = side_labels()
    upper = np.zeros_like(right)
    upper[70:] = True  # the upper part of the right branch
    partial, fault = swap_part(labels, 2, 3, upper)
    assert fault.details["partial"]
    [f] = check_sides(partial, ISO, HEAD_UP_AFFINE)
    assert not f.evidence["whole"] and f.evidence["label_side"] == "left" and "relabel" in f.action
    assert np.linalg.norm(np.asarray(f.location_vox) - np.asarray(fault.center_vox)) < 3


# --- QC: short cut-off ends need more evidence ---


def _cca_map(ref):
    return AnatomyMap({"t": ref.astype(np.int16)}, {"t": {1: "common_carotid_artery_left"}})


def test_a_short_cut_off_end_is_found_when_it_is_bright_and_full_width():
    ref = straight_vessel()
    broken = ref.copy()
    broken[80:] = False  # the last ~14 mm cut off; the CT still shows the vessel there
    report = check_mask(broken, ISO, image=ct_like(ref), anatomy=_cca_map(ref),
                        expected_arteries=["common_carotid_artery_left"])
    [f] = report.findings
    assert f.kind == "missing_branch" and not f.sure and 10 <= f.size_mm < 20
    assert f.evidence["short_stretch"]["ct_vs_vessel"] >= 0.7


def test_a_thin_sliver_or_a_dark_overreach_of_the_map_is_not_a_finding():
    ref = straight_vessel()
    sliver = ref.copy()
    sliver[95:, 20, 20] = True  # the map runs on past the tip as a one-voxel line
    anatomy = _cca_map(sliver | ref)
    assert check_mask(ref, ISO, image=ct_like(ref), anatomy=anatomy,
                      expected_arteries=["common_carotid_artery_left"]).findings == []
    longer = straight_vessel()
    cut = longer.copy()
    cut[80:] = False
    dark = ct_like(cut)  # the CT is soft tissue where the map says artery: the map overreaches
    assert check_mask(cut, ISO, image=dark, anatomy=_cca_map(longer),
                      expected_arteries=["common_carotid_artery_left"]).findings == []


def test_an_origin_gap_is_joined_along_the_anatomy_artery_and_read_as_a_gap():
    whole, right, _ = fork()
    broken, f = add_gap(whole, ISO, 5.0, np.random.default_rng(1), target=right, at_origin_mm=(0.0, 3.0))
    anatomy = AnatomyMap({"t": whole.astype(np.int16)}, {"t": {1: "common_carotid_artery_right"}})
    [g] = check_mask(broken, ISO, image=ct_like(whole), anatomy=anatomy).findings
    assert g.kind == "gap" and g.evidence["joined_by"] == "anatomy artery between the pieces"
    assert np.linalg.norm(np.asarray(g.location_vox) - np.asarray(f.center_vox)) <= 6
