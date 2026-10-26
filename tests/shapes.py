"""Synthetic vessels for tests: tubes with rounded ends ("capsules") in a 3D grid."""

from __future__ import annotations

import numpy as np


def capsule(shape, p0, p1, radius) -> np.ndarray:
    """Boolean mask of all voxels within `radius` of the segment p0 -> p1 (voxel coordinates)."""
    grid = np.indices(shape, dtype=float).reshape(3, -1).T
    p0 = np.asarray(p0, dtype=float)
    d = np.asarray(p1, dtype=float) - p0
    t = np.clip((grid - p0) @ d / (d @ d), 0.0, 1.0)
    closest = p0 + t[:, None] * d
    dist = np.linalg.norm(grid - closest, axis=1)
    return (dist <= radius).reshape(shape)


def straight_vessel(radius=3.0, shape=(100, 40, 40)) -> np.ndarray:
    """A straight tube along the first axis, like a common carotid artery."""
    return capsule(shape, (5, 20, 20), (94, 20, 20), radius)


def ct_like(mask, seed=0) -> np.ndarray:
    """A fake contrast CT: ~350 HU inside the vessel, ~40 HU soft tissue outside, plus noise."""
    rng = np.random.default_rng(seed)
    return 40.0 + 310.0 * mask + rng.normal(0.0, 15.0, mask.shape)


def t_vessel(with_branch=True, radius=3.0) -> np.ndarray:
    """A trunk with one side branch (a simple bifurcation)."""
    shape = (80, 40, 80)
    mask = capsule(shape, (5, 20, 20), (75, 20, 20), radius)
    if with_branch:
        mask |= capsule(shape, (40, 20, 20), (40, 20, 75), radius)
    return mask
