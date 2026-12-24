import numpy as np
import pytest

from conductor.benchmark.baselines import BASELINES, run_baseline
from conductor.core.connectivity import count_pieces
from shapes import capsule, straight_vessel

SP = (1.0, 1.0, 1.0)


def _gap(mask, z0, z1):
    out = mask.copy()
    out[z0:z1] = False
    return out


def _stray(shape=(100, 40, 40)):
    return capsule(shape, (50, 30, 32), (52, 30, 32), 1.5)


def test_largest_piece_removes_a_stray_but_also_a_cut_off_piece():
    v = straight_vessel()
    assert count_pieces(run_baseline("largest_piece", v | _stray(), SP)) == 1
    cut = _gap(v, 60, 64)
    kept = run_baseline("largest_piece", cut, SP)
    assert count_pieces(kept) == 1 and kept.sum() < cut.sum()  # the cut-off part is thrown away


def test_closing_bridges_a_short_gap_but_not_a_long_one():
    v = straight_vessel()
    assert count_pieces(run_baseline("closing", _gap(v, 50, 53), SP)) == 1
    assert count_pieces(run_baseline("closing", _gap(v, 40, 60), SP)) == 2


def test_join_nearest_joins_a_long_gap_and_a_stray():
    v = straight_vessel()
    joined = run_baseline("join_nearest", _gap(v, 40, 55) | _stray(), SP)
    assert count_pieces(joined) == 1  # bridged the 15 mm gap and tied the stray on


def test_join_nearest_leaves_pieces_out_of_reach():
    v = straight_vessel()
    far = capsule(v.shape, (50, 3, 3), (52, 3, 3), 1.0) & ~v
    out = run_baseline("join_nearest", v | far, (2.0, 2.0, 2.0))  # ~ 50 mm away at 2 mm voxels
    assert count_pieces(out) == 2


def test_every_baseline_keeps_an_intact_vessel_as_it_is():
    v = straight_vessel()
    for name in BASELINES:
        out = run_baseline(name, v, SP)
        assert count_pieces(out) == 1
        assert abs(int(out.sum()) - int(v.sum())) <= 0.02 * v.sum()


def test_unknown_baseline_is_refused():
    with pytest.raises(ValueError):
        run_baseline("magic", np.zeros((3, 3, 3), bool), SP)


def test_keeping_the_largest_piece_is_scored_as_deleting_true_vessel():
    from conductor.benchmark import make_case
    from conductor.benchmark.score import repair_metrics, repair_outcome
    from shapes import ct_like

    ref = straight_vessel()
    broken, _, key = make_case(ref, (1.0, 1.0, 1.0), [{"kind": "gap", "length_mm": 6}], seed=3, image=ct_like(ref))
    m = repair_metrics(run_baseline("largest_piece", broken, (1.0, 1.0, 1.0)), broken, ref, key)
    assert m["pieces_after"] == m["pieces_target"] == 1 and m["deleted_vessel_mm3"] > 50
    assert repair_outcome(m, False, False, False) == "dangerous: true vessel deleted"
