import numpy as np
import pytest
from shapes import straight_vessel

from conductor.core import count_pieces, piece_report


def test_empty_mask_has_no_pieces():
    empty = np.zeros((10, 10, 10), bool)
    assert count_pieces(empty) == 0
    report = piece_report(empty)
    assert report.n_pieces == 0
    assert report.largest_fraction == 0.0


def test_intact_vessel_is_one_piece():
    assert count_pieces(straight_vessel()) == 1


def test_gap_splits_vessel_into_two_pieces():
    vessel = straight_vessel()
    vessel[50:52] = False  # 2-voxel gap across the tube
    report = piece_report(vessel)
    assert report.n_pieces == 2
    assert sum(report.voxels) == vessel.sum()
    assert report.voxels[0] >= report.voxels[1]  # largest first


def test_corner_touch_hides_gap_with_26_connectivity():
    # Two voxels that meet only at a corner: a real gap in Slicer (faces),
    # but one piece if corners count.
    mask = np.zeros((4, 4, 4), bool)
    mask[1, 1, 1] = mask[2, 2, 2] = True
    assert count_pieces(mask, connectivity=6) == 2
    assert count_pieces(mask, connectivity=18) == 2
    assert count_pieces(mask, connectivity=26) == 1


def test_edge_touch_joins_with_18_connectivity():
    mask = np.zeros((4, 4, 4), bool)
    mask[1, 1, 1] = mask[2, 2, 1] = True
    assert count_pieces(mask, connectivity=6) == 2
    assert count_pieces(mask, connectivity=18) == 1


def test_volumes_use_voxel_spacing():
    vessel = straight_vessel()
    report = piece_report(vessel, spacing=(0.8, 0.5, 0.5))
    assert report.volumes_mm3[0] == pytest.approx(vessel.sum() * 0.2)
    assert report.largest_fraction == 1.0


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        count_pieces(np.zeros((5, 5), bool))
    with pytest.raises(ValueError):
        count_pieces(np.zeros((5, 5, 5), bool), connectivity=8)
