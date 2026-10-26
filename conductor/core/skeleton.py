"""Map of a vessel's centerline: endpoints, branch points and the segments between them.

Every centerline voxel is classified by how many centerline neighbours it has (out of 26):

- 1 neighbour   -> endpoint      (a vessel tip, or where the mask stops)
- 2 neighbours  -> plain segment (the middle of a vessel)
- 3+ neighbours -> branch point  (a bifurcation, e.g. CCA -> ICA + ECA)

Cutting the centerline at the branch points leaves the segments. A segment that contains an
endpoint is a "terminal" segment: a branch that could go missing without disconnecting the rest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from conductor.core.cldice import centerline

_CUBE = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class SkeletonGraph:
    skeleton: np.ndarray  # bool, same shape as the mask
    endpoints: np.ndarray  # (N, 3) voxel coordinates
    branch_points: np.ndarray  # (M, 3) voxel coordinates
    segments: np.ndarray  # int: segment number on centerline voxels, 0 elsewhere (incl. near branch points)
    n_segments: int

    def terminal_segments(self) -> list[int]:
        """Segments that end in an endpoint (could be removed without splitting the tree)."""
        ids = {int(self.segments[tuple(p)]) for p in self.endpoints}
        return sorted(i for i in ids if i > 0)

    def segment_points(self, seg: int) -> np.ndarray:
        """(K, 3) voxel coordinates of one segment."""
        return np.argwhere(self.segments == seg)


def neighbour_count(skel: np.ndarray) -> np.ndarray:
    """For each centerline voxel, how many of its 26 neighbours are also centerline (0 elsewhere)."""
    s = skel.astype(np.uint8)
    counts = ndimage.convolve(s, _CUBE.astype(np.uint8), mode="constant") - s
    return np.where(skel, counts, 0)


def analyze(mask: np.ndarray) -> SkeletonGraph:
    """Centerline of the mask, split into endpoints, branch points and segments."""
    skel = centerline(mask)
    nb = neighbour_count(skel)
    endpoints = skel & (nb == 1)
    branches = skel & (nb >= 3)
    # Remove a 1-voxel shell around each branch point so the segments come apart cleanly.
    seg_voxels = skel & ~ndimage.binary_dilation(branches, structure=_CUBE)
    segments, n = ndimage.label(seg_voxels, structure=_CUBE)
    return SkeletonGraph(
        skeleton=skel,
        endpoints=np.argwhere(endpoints),
        branch_points=np.argwhere(branches),
        segments=segments,
        n_segments=int(n),
    )


def segment_length_mm(points: np.ndarray, spacing) -> float:
    """Approximate length of a segment: number of centerline voxels x mean voxel size."""
    return float(len(points) * np.mean(spacing))
