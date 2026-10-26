"""Dice and clDice (centerline Dice) for 3D masks.

Dice measures volume overlap. A 2-voxel gap in a long vessel barely changes the volume, so Dice
stays high even though the vessel is broken. clDice (Shit et al., CVPR 2021) compares
centerlines (skeletons) instead:

- topology precision: share of the prediction's centerline that lies inside the reference mask
- topology sensitivity: share of the reference's centerline that lies inside the prediction mask
- clDice = harmonic mean of the two (like Dice, but for centerlines)

A gap in the prediction cuts the reference centerline where the prediction is missing, so
sensitivity drops. A prediction that is a bit too thick still contains the reference centerline,
so clDice stays high while Dice drops: clDice cares about connections, not wall thickness.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.morphology import skeletonize


@dataclass(frozen=True)
class ClDiceResult:
    tprec: float  # topology precision
    tsens: float  # topology sensitivity
    cldice: float


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    """Volume overlap: 2|P∩R| / (|P|+|R|). Both empty = 1.0 (nothing to find, nothing found)."""
    p, r = _binary_pair(pred, ref)
    total = p.sum() + r.sum()
    if total == 0:
        return 1.0
    return float(2 * np.logical_and(p, r).sum() / total)


def centerline(mask: np.ndarray) -> np.ndarray:
    """One-voxel-thin skeleton of a mask (Lee's 3D thinning, via scikit-image).

    Very small blobs can thin away to nothing; then the blob itself is used, so a non-empty
    mask always has a non-empty centerline.
    """
    m = np.asarray(mask) > 0
    if not m.any():
        return m
    skel = skeletonize(m)
    return skel if skel.any() else m


def cldice(pred: np.ndarray, ref: np.ndarray) -> ClDiceResult:
    """clDice between a predicted and a reference mask.

    Empty cases: both empty = perfect (1.0); only one empty = 0.0.
    """
    p, r = _binary_pair(pred, ref)
    if not p.any() and not r.any():
        return ClDiceResult(1.0, 1.0, 1.0)
    if not p.any() or not r.any():
        return ClDiceResult(0.0, 0.0, 0.0)

    skel_p = centerline(p)
    skel_r = centerline(r)
    tprec = float(np.logical_and(skel_p, r).sum() / skel_p.sum())
    tsens = float(np.logical_and(skel_r, p).sum() / skel_r.sum())
    score = 0.0 if tprec + tsens == 0 else 2 * tprec * tsens / (tprec + tsens)
    return ClDiceResult(tprec, tsens, float(score))


def _binary_pair(pred: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred) > 0
    r = np.asarray(ref) > 0
    if p.shape != r.shape:
        raise ValueError(f"shape mismatch: pred {p.shape} vs ref {r.shape}")
    return p, r
