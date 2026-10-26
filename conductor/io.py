"""Read and write NIfTI images (.nii / .nii.gz), the format nnU-Net and TotalSegmentator use."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np


@dataclass
class Volume:
    data: np.ndarray
    spacing: tuple[float, float, float]  # voxel size in mm along each array axis
    affine: np.ndarray  # voxel index -> scanner position (mm); keep it to save results in place


def load_nifti(path: str | Path, dtype=None) -> Volume:
    """Load a 3D NIfTI file. Arrays keep the file's axis order; spacing matches those axes."""
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj)
    if dtype is not None:
        data = data.astype(dtype)
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a 3D image, got shape {data.shape}")
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    return Volume(data, spacing, img.affine)


def save_nifti(data: np.ndarray, affine: np.ndarray, path: str | Path) -> None:
    """Save an array with the affine of the image it came from (so it lines up in Slicer)."""
    if data.dtype == bool:
        data = data.astype(np.uint8)
    nib.save(nib.Nifti1Image(data, affine), str(path))
