import numpy as np
import pytest
from shapes import HEAD_UP_AFFINE, capsule, ct_like, fork, straight_vessel

from conductor.benchmark import add_gap, add_occlusion, add_stray_piece, make_case, remove_branch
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


def test_report_round_trips_through_a_dict():
    ref = straight_vessel()
    broken, _ = add_gap(ref, ISO, 4.0, rng())
    report = check_mask(broken, ISO, image=ct_like(ref))
    assert QCReport.from_dict(report.to_dict()) == report
