"""Connected-component scores used in the vessel-repair literature: ccDice and Betti-0.

Dice and clDice barely move when a vessel breaks; these two count pieces instead.

- **Betti-0** is the number of connected pieces of a mask (a healthy vessel tree: 1). The error is
  |Betti-0(prediction) - Betti-0(reference)|.
- **ccDice** (Rougé, Merveille and Passat, "ccDice: a topology-aware Dice score based on connected
  components", TGI3 @ MICCAI 2024, LNCS 15239) is Dice over pieces instead of voxels. Every piece of one
  mask is paired with at most one piece of the other. A pairing counts in each direction where it covers
  at least `alpha` (default half) of the first piece: S(a, b) = |a ∩ b| / |a|. Pairings are taken greedily,
  best first, and ccDice = (pairings counted) / (pieces in prediction + pieces in reference). Two equal
  one-piece masks score 1.0; a vessel broken into 3 pieces against a 1-piece reference scores 1/4.

This follows the authors' reference code (github.com/PierreRouge/ccDice, `ccDice.py`), with the overlaps
counted in one pass instead of a loop over every pair. Like that code it uses full connectivity (26 in
3D, scikit-image's default); "Mind the Gap" (Drwiega et al., ShapeMI @ MICCAI 2026) reports both scores
for vessel repair. Conductor's own piece counts (`connectivity.count_pieces`) use 6-connectivity and stay
the basis of the "right" outcome; these scores are reported next to it so results compare with others'.
"""

from __future__ import annotations

import numpy as np

from conductor.core.connectivity import label_pieces


def betti0(mask: np.ndarray, connectivity: int = 26) -> int:
    """Number of connected pieces of a mask (0 for an empty mask)."""
    return label_pieces(np.asarray(mask) > 0, connectivity)[1]


def ccdice(pred: np.ndarray, ref: np.ndarray, alpha: float = 0.5, connectivity: int = 26) -> float:
    """ccDice between a predicted and a reference mask (1.0 = the same pieces, paired one to one)."""
    lp, n_pred = label_pieces(np.asarray(pred) > 0, connectivity)
    lr, n_ref = label_pieces(np.asarray(ref) > 0, connectivity)
    if n_pred + n_ref == 0:
        return 1.0
    if n_pred == 0 or n_ref == 0:
        return 0.0
    size_p = np.bincount(lp.ravel(), minlength=n_pred + 1)
    size_r = np.bincount(lr.ravel(), minlength=n_ref + 1)
    both = (lp > 0) & (lr > 0)
    pairs, overlap = np.unique(np.stack([lp[both], lr[both]]), axis=1, return_counts=True)
    # One entry per direction: (from, to, share of `from` covered by `to`). Prediction pieces are
    # numbered 1..n_pred and reference pieces n_pred+1.., as in the reference code, so the two
    # directions of one pairing are different entries.
    entries = []
    for (a, b), o in zip(pairs.T, overlap):
        entries.append((o / size_p[a], int(a), int(b) + n_pred))
        entries.append((o / size_r[b], int(b) + n_pred, int(a)))
    entries.sort(key=lambda e: -e[0])
    left, right, counted = set(), set(), 0
    for share, x, y in entries:
        if share < alpha:
            break
        if x not in left and y not in right:
            left.add(x)
            right.add(y)
            counted += 1
    return counted / (n_pred + n_ref)
