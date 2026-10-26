import numpy as np
import pytest
from shapes import straight_vessel

from conductor.io import load_nifti, save_nifti


def test_nifti_round_trip_keeps_data_and_spacing(tmp_path):
    mask = straight_vessel()
    affine = np.diag([0.8, 0.6, 0.6, 1.0])
    path = tmp_path / "mask.nii.gz"
    save_nifti(mask, affine, path)
    vol = load_nifti(path)
    assert np.array_equal(vol.data > 0, mask)
    assert vol.spacing == pytest.approx((0.8, 0.6, 0.6))  # NIfTI stores sizes as float32
    assert np.allclose(vol.affine, affine)
