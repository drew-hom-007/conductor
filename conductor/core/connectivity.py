"""Count the separate pieces of a 3D mask.

A healthy vessel tree is one connected piece. Extra pieces mean a break (a gap in the vessel)
or a stray blob. Which voxels count as "touching" decides the answer:

- 6-connectivity: voxels touch only through a shared face. This matches 3D Slicer's Islands tool.
- 26-connectivity: faces, edges and corners all count. Two pieces that meet only at a corner
  look joined, which can hide a real gap. Use 6 unless you have a reason not to.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

# connectivity -> rank passed to scipy's generate_binary_structure
_RANK = {6: 1, 18: 2, 26: 3}


@dataclass(frozen=True)
class PieceReport:
    """Pieces of a mask, largest first."""

    n_pieces: int
    voxels: tuple[int, ...]
    volumes_mm3: tuple[float, ...]

    @property
    def largest_fraction(self) -> float:
        """Share of the mask in the largest piece (1.0 = one piece; 0.0 = empty mask)."""
        total = sum(self.voxels)
        return self.voxels[0] / total if total else 0.0


def label_pieces(mask: np.ndarray, connectivity: int = 6) -> tuple[np.ndarray, int]:
    """Give every piece its own number (1, 2, ...); background stays 0.

    Returns (labelled array, number of pieces).
    """
    mask = np.asarray(mask)
    if mask.ndim != 3:
        raise ValueError(f"expected a 3D mask, got {mask.ndim}D")
    if connectivity not in _RANK:
        raise ValueError(f"connectivity must be 6, 18 or 26, got {connectivity}")
    structure = ndimage.generate_binary_structure(3, _RANK[connectivity])
    labels, n = ndimage.label(mask > 0, structure=structure)
    return labels, int(n)


def count_pieces(mask: np.ndarray, connectivity: int = 6) -> int:
    """Number of separate pieces in the mask."""
    return label_pieces(mask, connectivity)[1]


def piece_report(
    mask: np.ndarray,
    connectivity: int = 6,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> PieceReport:
    """Size of every piece in voxels and mm³, largest first.

    spacing is the voxel size in mm along each axis (from the image header).
    """
    labels, n = label_pieces(mask, connectivity)
    if n == 0:
        return PieceReport(0, (), ())
    counts = np.bincount(labels.ravel())[1:]  # drop background (label 0)
    counts = np.sort(counts)[::-1]
    voxel_mm3 = float(np.prod(spacing))
    return PieceReport(
        n_pieces=n,
        voxels=tuple(int(c) for c in counts),
        volumes_mm3=tuple(float(c) * voxel_mm3 for c in counts),
    )
