"""Simple repairs anyone would try first, to compare conductor against.

None of them looks at the CT, so none can tell a real blockage from a break in the mask: that is the
point of the comparison. Each takes a broken mask and returns a repaired one; none ever sends a case to
a person or a clinician.

- `largest_piece`: keep only the largest connected piece (a common segmentation post-processing step).
  Removes strays, but also throws away any cut-off piece of real vessel, and bridges nothing.
- `closing`: morphological closing with a ball (default 3 mm radius). Fills breaks shorter than about
  twice the radius, wherever they are, including a real blockage; it can also merge vessels that run
  close together.
- `closing_largest`: closing, then keep the largest piece.
- `join_nearest`: join every other piece to the main one with a straight tube between their nearest
  points, as wide as the vessel at the join (the "reconnect everything within reach" idea, e.g.
  Carneiro-Esteves et al. 2024, who note that a large reach makes false joins). Pieces farther than
  `max_join_mm` are left as they are. Joins strays to the vessel and bridges blockages.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from conductor.core.connectivity import label_pieces

BASELINES = ("largest_piece", "closing", "closing_largest", "join_nearest")


def largest_piece(mask: np.ndarray, spacing=None) -> np.ndarray:
    lab, n = label_pieces(mask > 0, 6)
    if n <= 1:
        return mask > 0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


def _ball(radius_mm: float, spacing) -> np.ndarray:
    r = [max(1, int(round(radius_mm / s))) for s in spacing]
    z, y, x = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    return (z * spacing[0]) ** 2 + (y * spacing[1]) ** 2 + (x * spacing[2]) ** 2 <= radius_mm ** 2


def closing(mask: np.ndarray, spacing, radius_mm: float = 3.0) -> np.ndarray:
    m = mask > 0
    if not m.any():
        return m
    ball = _ball(radius_mm, spacing)
    pad = np.array(ball.shape) // 2 + 1
    lo = np.maximum(np.argwhere(m).min(0) - pad, 0)
    hi = np.minimum(np.argwhere(m).max(0) + pad + 1, m.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    out = m.copy()
    padded = np.pad(m[box], [(p, p) for p in pad])  # closing near the box edge must not shrink the mask
    closed = ndimage.binary_closing(padded, structure=ball)
    out[box] |= closed[tuple(slice(p, -p) for p in pad)]
    return out


def closing_largest(mask: np.ndarray, spacing, radius_mm: float = 3.0) -> np.ndarray:
    return largest_piece(closing(mask, spacing, radius_mm))


def _tube(shape, p, q, radius_mm: float, spacing) -> np.ndarray:
    """Voxels within radius_mm of the segment p-q (voxel coordinates), in a box around it."""
    sp = np.asarray(spacing, float)
    p, q = np.asarray(p, float), np.asarray(q, float)
    pad = np.ceil(radius_mm / sp).astype(int) + 1
    lo = np.maximum(np.floor(np.minimum(p, q)).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(np.maximum(p, q)).astype(int) + pad + 1, shape)
    grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"), -1) * sp
    a, b = p * sp, q * sp
    ab = b - a
    t = np.clip(((grid - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    d = np.linalg.norm(grid - (a + t[..., None] * ab), axis=-1)
    out = np.zeros(shape, bool)
    out[tuple(slice(x, y) for x, y in zip(lo, hi))] = d <= radius_mm
    return out


def join_nearest(mask: np.ndarray, spacing, max_join_mm: float = 30.0) -> np.ndarray:
    full = mask > 0
    if not full.any():
        return full
    sp = np.asarray(spacing, float)
    pad = np.ceil(max_join_mm / sp).astype(int) + 2
    lo = np.maximum(np.argwhere(full).min(0) - pad, 0)
    hi = np.minimum(np.argwhere(full).max(0) + pad + 1, full.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    out = full[box].copy()  # work in a box around the mask; joins never reach past it
    while True:
        lab, n = label_pieces(out, 6)
        if n <= 1:
            break
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        main = lab == sizes.argmax()
        dist, idx = ndimage.distance_transform_edt(~main, sampling=sp, return_indices=True)
        d_others = np.where(out & ~main, dist, np.inf)
        p = np.unravel_index(np.argmin(d_others), out.shape)
        if d_others[p] > max_join_mm:
            break  # nothing left within reach
        q = tuple(int(idx[k][p]) for k in range(3))
        r = np.ceil(5.0 / sp).astype(int)  # vessel radius: median depth of the main piece within ~5 mm of q
        near = tuple(slice(max(c - k, 0), c + k + 1) for c, k in zip(q, r))
        depth = ndimage.distance_transform_edt(main[near], sampling=sp)[main[near]]
        radius = max(float(np.median(depth)) if depth.size else 0.0, float(sp.min()))
        out |= _tube(out.shape, p, q, radius, sp)
    result = full.copy()
    result[box] = out
    return result


def run_baseline(name: str, mask: np.ndarray, spacing) -> np.ndarray:
    if name == "largest_piece":
        return largest_piece(mask)
    if name == "closing":
        return closing(mask, spacing)
    if name == "closing_largest":
        return closing_largest(mask, spacing)
    if name == "join_nearest":
        return join_nearest(mask, spacing)
    raise ValueError(f"unknown baseline {name!r} (one of {', '.join(BASELINES)})")
