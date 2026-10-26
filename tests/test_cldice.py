import numpy as np
import pytest
from shapes import straight_vessel, t_vessel

from conductor.core import centerline, cldice, count_pieces, dice


def test_identical_masks_score_perfectly():
    vessel = straight_vessel()
    assert dice(vessel, vessel) == 1.0
    result = cldice(vessel, vessel)
    assert result.cldice == pytest.approx(1.0)


def test_empty_cases():
    empty = np.zeros((10, 10, 10), bool)
    full = np.zeros((10, 10, 10), bool)
    full[3:7, 3:7, 3:7] = True
    assert dice(empty, empty) == 1.0
    assert cldice(empty, empty).cldice == 1.0
    assert dice(full, empty) == 0.0
    assert cldice(full, empty).cldice == 0.0
    assert cldice(empty, full).cldice == 0.0


def test_centerline_is_thin_and_inside_the_vessel():
    vessel = straight_vessel()
    skel = centerline(vessel)
    assert skel.any()
    assert not np.any(skel & ~vessel)
    assert skel.sum() < vessel.sum() / 10


def test_small_gap_hides_from_overlap_scores_but_not_piece_count():
    # The core problem conductor exists for: a broken vessel still scores
    # high on Dice (and clDice), but the piece count shows the break.
    ref = straight_vessel()
    pred = ref.copy()
    pred[50:52] = False
    assert dice(pred, ref) > 0.95
    assert cldice(pred, ref).cldice > 0.95
    assert count_pieces(pred) == 2


def test_too_thick_prediction_hurts_dice_but_not_cldice():
    ref = straight_vessel(radius=3.0)
    pred = straight_vessel(radius=4.5)
    assert dice(pred, ref) < 0.85
    assert cldice(pred, ref).cldice > 0.99


def test_missing_branch_drops_topology_sensitivity():
    ref = t_vessel(with_branch=True)
    pred = t_vessel(with_branch=False)
    result = cldice(pred, ref)
    assert result.tprec > 0.99  # everything predicted is real vessel
    assert result.tsens < 0.75  # but a big part of the tree is missing


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        dice(np.zeros((4, 4, 4)), np.zeros((4, 4, 5)))
