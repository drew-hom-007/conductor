import numpy as np
import pytest
from shapes import capsule, ct_like, straight_vessel

from conductor.benchmark import make_case
from conductor.benchmark.centerline_score import reference_tree, score_tree
from conductor.core.centerline_tree import extract_tree
from conductor.core.flow import MU, PA_PER_MMHG, pressure_drop, stretch

ISO = (1.0, 1.0, 1.0)


def test_a_straight_tube_gives_the_poiseuille_pressure_drop():
    r, length, q = 3.0, 20.0, 4.0
    dp = pressure_drop([r] * 21, [1.0] * 20, q_ml_s=q)
    poiseuille = 8 * MU * q * 1e-6 * length / 1000 / (np.pi * (r / 1000) ** 4) / PA_PER_MMHG
    assert dp["expansion_mmHg"] == 0 and dp["total_mmHg"] == pytest.approx(poiseuille, rel=0.01)


def test_a_narrowing_adds_a_loss_that_grows_steeply_with_how_narrow_it_is():
    steps = [1.0] * 20
    half = pressure_drop([3] * 8 + [1.5] * 5 + [3] * 8, steps)
    quarter = pressure_drop([3] * 8 + [0.75] * 5 + [3] * 8, steps)
    # Young-Tsai expansion loss by hand: 1.52 * 1060/2 * U0^2 * (A0/Amin - 1)^2 with U0 = Q/A0.
    u0 = 4e-6 / (np.pi * 0.003 ** 2)
    assert half["expansion_mmHg"] == pytest.approx(1.52 * 530 * u0 ** 2 * 9 / PA_PER_MMHG, rel=0.01)
    assert quarter["total_mmHg"] > 10 * half["total_mmHg"]
    assert half["min_radius_mm"] == 1.5 and half["normal_radius_mm"] == 3.0


def test_one_bad_voxel_of_radius_does_not_make_a_narrowing():
    assert pressure_drop([3] * 10 + [0.5] + [3] * 10, [1.0] * 20)["expansion_mmHg"] == 0


def test_a_bad_profile_is_refused():
    with pytest.raises(ValueError):
        pressure_drop([3.0], [])


def test_the_stretch_through_a_region_keeps_a_margin_on_each_side():
    tree = extract_tree(straight_vessel(), ISO)
    region = np.zeros((100, 40, 40), bool)
    region[45:55] = True
    radii, steps = stretch(tree, region, margin_mm=5.0)
    assert 19 <= sum(steps) <= 21 and len(radii) == len(steps) + 1
    assert stretch(tree, np.zeros_like(region)) is None


def test_a_too_thin_bridge_shows_up_as_an_extra_pressure_drop_and_a_filled_occlusion_as_flow():
    ref = straight_vessel(radius=4.0)
    broken, _, key = make_case(ref, ISO, [{"kind": "gap", "length_mm": 10}], seed=3, image=ct_like(ref))
    rtree, occluded, removed = reference_tree(ref, broken, key)
    right = score_tree(extract_tree(ref, ISO, added=ref & ~broken), rtree, key, occluded, removed)["faults"][0]
    thin_mask = broken | capsule(ref.shape, (5, 20, 20), (94, 20, 20), 1.5)
    thin = score_tree(extract_tree(thin_mask, ISO, added=thin_mask & ~broken), rtree, key, occluded,
                      removed)["faults"][0]
    assert right["dp_model_mmHg"] == pytest.approx(right["dp_true_mmHg"], abs=0.05)
    # A false narrowing a CFD run would see (the tree measures the 1.5 mm bridge as 2 mm: whole voxels).
    assert thin["dp_model_mmHg"] > 0.3 and thin["dp_model_mmHg"] > 10 * right["dp_true_mmHg"]
    left_open = score_tree(extract_tree(broken, ISO), rtree, key, occluded, removed)["faults"][0]
    assert "dp_model_mmHg" not in left_open  # an open gap isn't modelled at all

    obroken, _, okey = make_case(ref, ISO, [{"kind": "occlusion", "length_mm": 6}], seed=3, image=ct_like(ref))
    rtree, occluded, removed = reference_tree(ref, obroken, okey)
    filled = score_tree(extract_tree(ref, ISO), rtree, okey, occluded, removed)["faults"][0]
    assert filled["dp_model_mmHg"] is not None and filled["dp_true_mmHg"] is None
