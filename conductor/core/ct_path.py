"""CT brightness along a path through a break: is the vessel there bright (contrast flows) or dark?

One rule for every route that can bridge a gap (the standard repair and the agent's tools), so a
half-dark break is treated the same way whoever handles it:

    clearly bright = median at least `clear_ratio` (0.7) of the vessel, and no 2 mm stretch darker than
                     `dark_fraction` (0.5, QC's own dark cutoff)

Anything else (in between, or with a dark stretch) is not bridged automatically: it may be a blocked
artery (an occlusion), so a person or a clinician decides.
"""

from __future__ import annotations

import numpy as np

from conductor.core.connectivity import label_pieces

CLEAR_RATIO = 0.7
DARK_FRACTION = 0.5


def binned_ratios(pts, a, b, sp, image, ref, bin_mm=2.0, min_samples=3) -> dict | None:
    """Median CT / ref of the points, in bins of `bin_mm` along the a -> b direction.

    "darkest" only counts bins with at least `min_samples` points (when any bin has that many): a bin
    with one or two voxels is mostly noise. A straight line has few points per bin, so it uses them all.
    """
    if pts is None or not len(pts) or not ref:
        return None
    a, b, sp = np.asarray(a, float), np.asarray(b, float), np.asarray(sp, float)
    axis = (b - a) * sp
    length = float(np.linalg.norm(axis))
    along = ((pts - a) * sp) @ (axis / max(length, 1e-9))
    bins = np.floor(along / bin_mm).astype(int)
    vals = image[tuple(np.asarray(pts).T)] / ref
    keys = np.unique(bins)
    ratios = [round(float(np.median(vals[bins == k])), 2) for k in keys]
    counts = [int((bins == k).sum()) for k in keys]
    solid = [r for r, n in zip(ratios, counts) if n >= min_samples] or ratios
    return {"ratios": ratios, "samples_per_bin": counts, "median": round(float(np.median(vals)), 2),
            "darkest": min(solid), "samples": int(len(pts))}


def line_points(mask, sp, a, b) -> np.ndarray:
    """Voxels on the straight line a -> b (every 0.5 mm) that are not already in the mask."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.linalg.norm((b - a) * np.asarray(sp, float)))
    t = np.linspace(0.0, 1.0, max(int(np.ceil(length / 0.5)) + 1, 2))
    vox = np.unique(np.round(a + t[:, None] * (b - a)).astype(int), axis=0)
    return vox[~np.asarray(mask)[tuple(vox.T)]]


def clearly_bright(profile, clear_ratio=CLEAR_RATIO, dark_fraction=DARK_FRACTION) -> bool:
    return profile is not None and profile["median"] >= clear_ratio and profile["darkest"] >= dark_fraction


def describe(profile, clear_ratio=CLEAR_RATIO, dark_fraction=DARK_FRACTION) -> str:
    """The profile in a few words (numbers first)."""
    if profile is None:
        return "no CT samples"
    m, d = profile["median"], profile["darkest"]
    if d < dark_fraction:
        return f"a 2 mm stretch is dark ({d}x, below {dark_fraction}x; median {m}x)"
    if m >= clear_ratio:
        return f"clearly bright (median {m}x, darkest {d}x)"
    return f"in between (median {m}x, needs {clear_ratio}x; darkest {d}x)"


def vessel_hu(mask, image) -> float | None:
    """Median CT of the largest piece of the mask: the reference brightness of the vessel."""
    mask = np.asarray(mask) > 0
    if image is None or not mask.any():
        return None
    labels, _ = label_pieces(mask)
    main = int(np.argmax(np.bincount(labels.ravel())[1:])) + 1
    return float(np.median(np.asarray(image)[labels == main]))
