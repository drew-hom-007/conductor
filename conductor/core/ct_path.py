"""CT brightness along a path through a break: is the vessel there bright (contrast flows) or dark?

One rule for every route that can bridge a gap (the standard repair and the agent's tools), so a
half-dark break is treated the same way whoever handles it:

    clearly bright = median at least `clear_ratio` (0.7) of the vessel, and no 2 mm stretch darker than
                     `dark_fraction` (0.5, QC's own dark cutoff)

Anything else (in between, or with a dark stretch) is not bridged automatically: it may be a blocked
artery (an occlusion), so a person or a clinician decides.

Brightness says the vessel is there, not how wide it is: a real narrowing (a stenosis) can be bright all
the way through. bright_width() measures how wide the bright lumen is along the path, so a bridge can be
sized from the CT instead of from the ends alone.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from conductor.core.connectivity import label_pieces

CLEAR_RATIO = 0.7
DARK_FRACTION = 0.5
BRIGHT_EDGE = 0.5  # the lumen's edge: half the vessel's brightness (between contrast and soft tissue)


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


def bright_width(image, sp, a, b, ref, search_mm, edge=BRIGHT_EDGE, station_mm=0.75, ends_mm=(2.0, 6.0)):
    """How wide the bright lumen is along a -> b, against the same measure just outside each end.

    The CT is thresholded at `edge` x `ref` (the vessel's brightness) within `search_mm` of the a -> b axis,
    keeping the bright regions that touch the axis. Every `station_mm` along the axis, the bright voxels in
    a slab about one voxel thick across it (tent-weighted) give an area, and the radius of a circle of that area. The same is
    measured 2-6 mm beyond each end (on the vessel that is still there), and each station's radius is
    divided by the thinner end's: about 1 in a plain gap, well below 1 where the lumen really narrows.
    Measuring the ends the same way cancels what a threshold does to absolute width (partial volume, a
    dimmer artery). Returns {"t_mm": along, "ratio": ratios, "end_radius_mm": ...} or None when there is
    nothing to compare with (no CT, no bright lumen at an end).
    """
    if image is None or not ref:
        return None
    sp = np.asarray(sp, float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = (b - a) * sp
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    u = axis / length
    reach = ends_mm[1] + search_mm + float(sp.max())
    pad = np.ceil(reach / sp).astype(int)
    lo = np.maximum(np.floor(np.minimum(a, b)).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(np.maximum(a, b)).astype(int) + pad + 1, np.asarray(image).shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    sub = np.asarray(image)[box]
    rel = (np.indices(sub.shape).reshape(3, -1).T + lo - a) * sp
    along = rel @ u
    perp = np.linalg.norm(rel - along[:, None] * u, axis=1)
    near = (perp <= search_mm) & (along >= -ends_mm[1] - sp.max()) & (along <= length + ends_mm[1] + sp.max())
    bright = (sub.reshape(-1) >= edge * ref) & near
    labels, n = ndimage.label(bright.reshape(sub.shape), structure=np.ones((3, 3, 3)))
    if not n:
        return None
    on_axis = np.unique(labels.reshape(-1)[bright & (perp <= float(sp.max()))])
    lumen = np.isin(labels.reshape(-1), on_axis[on_axis > 0])
    s_l, voxel, slab = along[lumen], float(np.prod(sp)), float(sp.max())

    def radius(t):  # tent-weighted slab: a stack of voxel planes counts once wherever t falls between them
        area = float(np.clip(1.0 - np.abs(s_l - t) / slab, 0.0, None).sum()) * voxel / slab
        return float(np.sqrt(area / np.pi))

    ends = [np.median([radius(t) for t in np.arange(lo_t, hi_t + 1e-9, station_mm)])
            for lo_t, hi_t in ((-ends_mm[1], -ends_mm[0]), (length + ends_mm[0], length + ends_mm[1]))]
    end_r = float(min(ends))
    if end_r <= 0:
        return None
    t = np.linspace(0.0, length, max(int(np.ceil(length / station_mm)) + 1, 2))
    raw = np.array([radius(x) for x in t]) / end_r
    smooth = np.array([np.median(raw[max(i - 1, 0):i + 2]) for i in range(len(raw))])  # one-station noise out
    return {"t_mm": t, "ratio": smooth, "end_radius_mm": round(end_r, 2)}
