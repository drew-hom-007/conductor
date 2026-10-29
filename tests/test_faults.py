import numpy as np
import pytest
from shapes import capsule, ct_like, straight_vessel, t_vessel

from conductor.benchmark import (
    AnswerKey,
    add_gap,
    add_occlusion,
    add_stray_piece,
    make_case,
    remove_branch,
    swap_sides,
)
from conductor.core import cldice, count_pieces

ISO = (1.0, 1.0, 1.0)


def rng(seed=0):
    return np.random.default_rng(seed)


# --- gap ---


@pytest.mark.parametrize("seed", range(5))
def test_gap_splits_the_vessel_once(seed):
    ref = straight_vessel()
    new, f = add_gap(ref, ISO, 4.0, rng(seed))
    removed = ref & ~new
    assert count_pieces(new) == 2
    assert f.kind == "gap" and f.pieces_delta == 1 and f.should_repair
    assert f.voxels_changed == removed.sum() > 0
    assert len(np.unique(np.argwhere(removed)[:, 0])) == 4  # exactly 4 slices of a 1 mm vessel
    assert not new[f.center_vox]  # the key points at the hole


def test_gap_length_is_in_mm_not_voxels():
    ref = straight_vessel()
    new, _ = add_gap(ref, (2.0, 1.0, 1.0), 6.0, rng())  # 2 mm slices -> 6 mm = 3 slices
    assert len(np.unique(np.argwhere(ref & ~new)[:, 0])) == 3


def test_gap_stays_away_from_tips():
    ref = straight_vessel()
    for seed in range(10):
        _, f = add_gap(ref, ISO, 4.0, rng(seed))
        assert 15 <= f.center_vox[0] <= 84


def test_gap_shorter_than_a_voxel_is_refused():
    with pytest.raises(ValueError):
        add_gap(straight_vessel(), ISO, 0.5, rng())


# --- occlusion ---


def test_occlusion_darkens_the_ct_only_where_the_vessel_was_removed():
    ref = straight_vessel()
    ct = ct_like(ref)
    new, new_ct, f = add_occlusion(ref, ct, ISO, 6.0, rng())
    removed = ref & ~new
    assert f.kind == "occlusion" and not f.should_repair
    assert count_pieces(new) == 2
    assert abs(new_ct[removed].mean() - 40.0) < 10.0  # soft tissue, no contrast
    assert np.array_equal(new_ct[~removed], ct[~removed])  # nothing else touched
    assert ct[removed].mean() > 300.0  # original was contrast-filled


# --- missing branch ---


@pytest.mark.parametrize("seed", range(5))
def test_missing_branch_removes_part_of_the_tree_without_splitting_it(seed):
    ref = t_vessel()
    new, f = remove_branch(ref, ISO, rng(seed))
    assert f.kind == "missing_branch" and f.should_repair
    assert count_pieces(new) == 1 and f.pieces_delta == 0
    assert f.size_mm >= 10.0
    assert f.voxels_changed == (ref & ~new).sum() > 0
    assert cldice(new, ref).tsens < 0.9  # a real share of the centerline is gone


def test_missing_branch_records_its_ends_and_never_splits_the_tree():
    ref = t_vessel()
    for seed in range(10):
        new, f = remove_branch(ref, ISO, rng(seed))
        assert count_pieces(new) == 1
        tip, far = (np.array(e) for e in f.details["ends_vox"])
        assert np.linalg.norm(tip - far) >= 10  # the two ends span the branch
        assert ref[tuple(tip)] and not new[tuple(tip)]  # the tip was removed with the branch


def test_missing_branch_needs_a_long_enough_branch():
    with pytest.raises(ValueError):
        remove_branch(t_vessel(), ISO, rng(), min_length_mm=500.0)


# --- stray piece ---


@pytest.mark.parametrize("seed", range(5))
def test_stray_piece_adds_one_separate_blob(seed):
    ref = straight_vessel()
    new, f = add_stray_piece(ref, ISO, rng(seed), radius_mm=2.0)
    assert f.kind == "stray_piece" and f.pieces_delta == 1
    assert count_pieces(new, connectivity=26) == 2  # not touching, even at a corner
    assert 20 <= f.voxels_changed <= 50  # ~ 4/3 * pi * 2^3 = 33 voxels
    assert new[f.center_vox] and not ref[f.center_vox]
    assert np.array_equal(new & ref, ref)  # the vessel itself is untouched


# --- side swap ---


def test_swap_sides_swaps_two_labels():
    labels = np.zeros((4, 4, 4), np.uint8)
    labels[0], labels[1], labels[2] = 1, 2, 3
    new, f = swap_sides(labels, 2, 3)
    assert (new[1] == 3).all() and (new[2] == 2).all() and (new[0] == 1).all()
    assert f.kind == "side_swap" and f.voxels_changed == 32
    with pytest.raises(ValueError):
        swap_sides(labels, 2, 9)


# --- whole case + answer key ---

PLAN = [
    {"kind": "gap", "length_mm": 3},
    {"kind": "occlusion", "length_mm": 5},
    {"kind": "stray_piece"},
]


def test_make_case_applies_every_fault_and_keeps_them_apart():
    ref = straight_vessel()
    broken, ct, key = make_case(ref, ISO, PLAN, seed=7, image=ct_like(ref))
    assert [f.kind for f in key.faults] == ["gap", "occlusion", "stray_piece"]
    assert count_pieces(broken) == 1 + sum(f.pieces_delta for f in key.faults) == 4
    centers = np.array([f.center_vox for f in key.faults], float)
    dists = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    assert dists[np.triu_indices(3, 1)].min() >= 15.0


def test_same_seed_gives_the_same_case():
    ref = straight_vessel()
    a, _, key_a = make_case(ref, ISO, PLAN, seed=3, image=ct_like(ref))
    b, _, key_b = make_case(ref, ISO, PLAN, seed=3, image=ct_like(ref))
    assert np.array_equal(a, b)
    assert key_a.to_json() == key_b.to_json()


def test_answer_key_survives_a_round_trip_through_json():
    ref = straight_vessel()
    _, _, key = make_case(ref, ISO, PLAN, seed=1, image=ct_like(ref), case_id="case_001")
    again = AnswerKey.from_json(key.to_json())
    assert again == key


def test_occlusion_without_an_image_is_refused():
    with pytest.raises(ValueError):
        make_case(straight_vessel(), ISO, [{"kind": "occlusion", "length_mm": 5}], seed=0)


# --- target: only break chosen vessels ---


def upper_half(mask):
    target = np.zeros_like(mask)
    target[50:] = mask[50:]
    return target


@pytest.mark.parametrize("seed", range(5))
def test_gap_stays_inside_the_target(seed):
    ref = straight_vessel()
    target = upper_half(ref)
    new, f = add_gap(ref, ISO, 4.0, rng(seed), target=target)
    removed = ref & ~new
    assert target[f.center_vox]
    assert removed.any() and not (removed & ~target).any()


def test_occlusion_stays_inside_the_target():
    ref = straight_vessel()
    target = upper_half(ref)
    new, new_ct, f = add_occlusion(ref, ct_like(ref), ISO, 5.0, rng(), target=target)
    assert target[f.center_vox] and not ((ref & ~new) & ~target).any()


@pytest.mark.parametrize("seed", range(5))
def test_missing_branch_only_removes_the_target_branch(seed):
    ref = t_vessel()
    trunk = t_vessel(with_branch=False)
    side_branch = ref & ~trunk  # the target: the side branch only
    new, f = remove_branch(ref, ISO, rng(seed), target=side_branch)
    removed = ref & ~new
    assert removed.any() and not (removed & ~side_branch).any()
    assert np.array_equal(new & trunk, trunk)  # trunk untouched
    assert f.center_vox[2] > 30  # midpoint is out along the branch


def test_stray_piece_goes_next_to_the_target():
    ref = t_vessel()
    side_branch = ref & ~t_vessel(with_branch=False)
    for seed in range(5):
        _, f = add_stray_piece(ref, ISO, rng(seed), target=side_branch)
        branch_pts = np.argwhere(side_branch)
        nearest = np.linalg.norm(branch_pts - np.array(f.center_vox), axis=1).min()
        assert nearest <= 3.0 + 12.0 + 2.0 + 2.0  # vessel radius + max distance + blob radius + rounding


def test_target_with_no_room_is_refused():
    ref = straight_vessel()
    tiny = np.zeros_like(ref)
    tiny[5:8] = ref[5:8]  # only the very tip: no plain segment to cut
    with pytest.raises(ValueError):
        add_gap(ref, ISO, 4.0, rng(), target=tiny)
    with pytest.raises(ValueError):
        add_gap(ref, ISO, 4.0, rng(), target=np.zeros((3, 3, 3), bool))  # wrong shape


def test_make_case_respects_the_target():
    ref = straight_vessel()
    target = upper_half(ref)
    plan = [{"kind": "gap", "length_mm": 3}, {"kind": "occlusion", "length_mm": 4}]
    broken, _, key = make_case(ref, ISO, plan, seed=2, image=ct_like(ref), target=target)
    assert all(target[f.center_vox] for f in key.faults)
    assert not ((ref & ~broken) & ~target).any()


def test_fault_positions_are_in_full_volume_coordinates():
    # Put the vessel in a much bigger volume so make_case has to crop.
    big = np.zeros((140, 120, 120), bool)
    big[20:120, 40:80, 40:80] = straight_vessel()
    broken, _, key = make_case(big, ISO, [{"kind": "gap", "length_mm": 3}], seed=0)
    assert not broken[key.faults[0].center_vox] and big[key.faults[0].center_vox]


# --- hard faults and the split check ---


def test_a_cut_that_leaves_a_loose_voxel_but_no_break_does_not_count():
    from conductor.benchmark.faults import _cut_region, _splits
    from conductor.core import count_pieces

    shape = (100, 40, 40)
    ring = (capsule(shape, (10, 20, 12), (90, 20, 12), 3.0) | capsule(shape, (10, 20, 28), (90, 20, 28), 3.0)
            | capsule(shape, (10, 20, 12), (10, 20, 28), 3.0) | capsule(shape, (90, 20, 12), (90, 20, 28), 3.0))
    axis = np.array([1.0, 0.0, 0.0])
    region = _cut_region(ring, ISO, (50, 20, 12), axis, 5.0, 3.0)
    cut = ring & ~region
    cut[50, 20, 12] = True  # one voxel left behind in the middle of the cut
    assert count_pieces(cut) == 2  # one more piece than before ...
    assert not _splits(cut, ISO, (50, 20, 12), axis, 5.0, 3.0)  # ... but the vessel is still joined
    straight = straight_vessel()
    region = _cut_region(straight, ISO, (50, 20, 20), axis, 5.0, 3.0)
    assert _splits(straight & ~region, ISO, (50, 20, 20), axis, 5.0, 3.0)


def test_second_gap_can_be_placed_close_to_the_first():
    ref = straight_vessel()
    plan = [{"kind": "gap", "length_mm": 4}, {"kind": "gap", "length_mm": 4, "near_previous_mm": (12, 20)}]
    broken, _, key = make_case(ref, ISO, plan, seed=3)
    a, b = (np.array(f.center_vox) for f in key.faults)
    assert 12 <= np.linalg.norm(a - b) <= 20
    assert count_pieces(broken) == 3  # a short loose piece between the two breaks


def test_half_dark_occlusion_keeps_part_of_the_vessel_brightness():
    ref = straight_vessel()
    ct = ct_like(ref)
    broken, new_ct, fault = add_occlusion(ref, ct, ISO, 6.0, rng(), dim_fraction=0.5)
    region = ref & ~broken
    assert abs(np.median(new_ct[region]) / np.median(ct[region]) - 0.5) < 0.05
    assert fault.details["dim_fraction"] == 0.5 and not fault.should_repair
