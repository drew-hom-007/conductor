"""Break a vessel mask on purpose, in known ways, and record exactly what was done.

Each fault maker returns the changed mask and a Fault (one entry of the answer key).

| kind           | what it does                                                     | a good agent should    |
|----------------|------------------------------------------------------------------|------------------------|
| gap            | removes a short piece of vessel; the CT still shows contrast     | bridge it              |
| occlusion      | removes a piece AND makes the CT dark there (real blocked artery) | flag it, NOT bridge it |
| missing_branch | removes a whole terminal branch (e.g. a cut-off ICA tip)          | add it back            |
| stray_piece    | adds a small separate blob near the vessel                        | delete it              |
| side_swap      | swaps two labels (e.g. right <-> left carotid)                    | swap them back         |

All sizes are in mm, so the same settings work for any voxel spacing.

Every fault maker takes an optional `target`: a mask of the vessels where faults are allowed (e.g. only
the carotids in a whole arch tree). Faults are placed on the target's centerline and only change target
voxels, so the rest of the tree stays exactly as it was.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from conductor.core.cldice import centerline
from conductor.core.connectivity import count_pieces, label_pieces
from conductor.core.skeleton import analyze, segment_length_mm

_TOUCH = ndimage.generate_binary_structure(3, 3)  # 26-neighbourhood: "touching" includes corners


@dataclass
class Fault:
    kind: str
    center_vox: tuple[int, int, int] | None  # where the fault is (voxel index); None for side_swap
    size_mm: float  # gap/occlusion length, branch length, or blob diameter
    voxels_changed: int
    pieces_delta: int  # change in 6-connected piece count caused by this fault
    should_repair: bool  # False only for occlusions: the vessel really is blocked
    details: dict = field(default_factory=dict)


# --- gap and occlusion -------------------------------------------------------------------------


def add_gap(mask, spacing, length_mm, rng, avoid=(), min_separation_mm=15.0, max_tries=20,
            target=None, near_previous_mm=None):
    """Remove a `length_mm` piece of vessel somewhere along a plain segment.

    The CT is left alone, so the vessel is still visible there: this is a model miss that should be
    bridged. near_previous_mm=(lo, hi) puts it that far from the previous fault (the last in `avoid`),
    e.g. two breaks close together that leave a short loose piece between them. Returns (new mask, Fault).
    """
    new, region, center, delta, radius = _place_cut(
        mask, spacing, length_mm, rng, avoid, min_separation_mm, max_tries, target, near_previous_mm
    )
    fault = Fault("gap", center, float(length_mm), int(region.sum()), delta, True,
                  {"vessel_radius_mm": round(radius, 2)})
    return new, fault


def add_occlusion(mask, image, spacing, length_mm, rng, dim_hu=40.0, noise_hu=10.0,
                  avoid=(), min_separation_mm=15.0, max_tries=20, target=None, dim_fraction=None,
                  near_previous_mm=None):
    """Like add_gap, but the CT is darkened to soft-tissue HU where the lumen was removed.

    That is what a real occlusion looks like: no contrast gets through, so there is nothing to
    segment. An agent that bridges this has invented a vessel. With `dim_fraction`, the lumen is
    darkened to that fraction of its own brightness instead (e.g. 0.5: half dark, a hard call between
    a blocked vessel and a dim one). Returns (new mask, new image, Fault).
    """
    new, region, center, delta, radius = _place_cut(
        mask, spacing, length_mm, rng, avoid, min_separation_mm, max_tries, target, near_previous_mm
    )
    img = np.array(image, copy=True)
    details = {"vessel_radius_mm": round(radius, 2)}
    if dim_fraction is not None:
        lumen_hu = float(np.median(img[region]))
        dim_hu, noise_hu = dim_fraction * lumen_hu, dim_fraction * noise_hu
        details.update(dim_fraction=float(dim_fraction), lumen_hu=round(lumen_hu, 1))
    img[region] = (dim_hu + rng.normal(0.0, noise_hu, int(region.sum()))).astype(img.dtype)
    details["dim_hu"] = round(float(dim_hu), 1)
    fault = Fault("occlusion", center, float(length_mm), int(region.sum()), delta, False, details)
    return new, img, fault


def _place_cut(mask, spacing, length_mm, rng, avoid, min_separation_mm, max_tries, target=None,
               near_previous_mm=None):
    """Pick a spot on a plain segment (away from tips, branches and earlier faults) and cut there.

    The cut is a short cylinder across the vessel, `length_mm` long along the local centerline
    direction. A cut only counts if the vessel just before it and just after it end up in different
    pieces: counting pieces is not enough, since a cut can leave a loose voxel (one more piece) while
    the vessel stays joined to the tree some other way.
    """
    mask = np.asarray(mask) > 0
    target = _check_target(target, mask)
    if length_mm < max(spacing):
        raise ValueError(f"length_mm={length_mm} is shorter than one voxel ({max(spacing)} mm)")
    graph = analyze(mask)
    pts = np.argwhere(graph.skeleton)
    nodes = np.concatenate([graph.endpoints, graph.branch_points])
    ok = _far_from(pts, nodes, spacing, length_mm / 2 + 5.0)
    if near_previous_mm is not None and len(avoid):
        lo, hi = near_previous_mm
        d = np.linalg.norm((pts - np.asarray(avoid[-1])) * np.asarray(spacing, float), axis=1)
        ok &= (d >= lo) & (d <= hi) & _far_from(pts, avoid[:-1], spacing, min_separation_mm)
    else:
        ok &= _far_from(pts, avoid, spacing, min_separation_mm)
    ok &= _in_target(pts, target)
    candidates = pts[ok]
    if len(candidates) == 0:
        raise ValueError("no plain vessel segment left to cut (too short, or too close to other faults)")

    before = count_pieces(mask)
    for i in rng.permutation(len(candidates))[:max_tries]:
        c = candidates[i]
        radius = local_radius_mm(mask, spacing, c)
        direction = _direction(pts, c, spacing, max(3 * radius, length_mm, 4.0))
        region = _cut_region(mask, spacing, c, direction, length_mm, radius)
        if target is not None:
            region &= target
        new = mask & ~region
        delta = count_pieces(new) - before
        if delta >= 1 and _splits(new, spacing, c, direction, length_mm, radius):
            return new, region, tuple(int(v) for v in c), delta, radius
    raise ValueError(f"no cut split the vessel in {max_tries} tries")


def _cut_region(mask, spacing, center, direction, length_mm, radius_mm):
    """Mask voxels inside a cylinder across the vessel: -L/2 <= along < L/2, within 2r+1 mm of the axis."""
    cut_r = 2.0 * radius_mm + 1.0
    box, lo = _box(center, length_mm / 2 + cut_r + 2.0, spacing, mask.shape)
    sub = mask[box]
    rel = (np.indices(sub.shape).reshape(3, -1).T + lo - center) * np.asarray(spacing, float)
    along = rel @ direction
    perp = np.linalg.norm(rel - along[:, None] * direction, axis=1)
    inside = (along >= -length_mm / 2) & (along < length_mm / 2) & (perp <= cut_r)
    region = np.zeros(mask.shape, bool)
    region[box] = inside.reshape(sub.shape) & sub
    return region


def _splits(new, spacing, center, direction, length_mm, radius_mm, side_mm=3.0):
    """True if the vessel just before the cut and just after it lie in different pieces of `new`."""
    box, lo = _box(center, length_mm / 2 + side_mm + 2.0 * radius_mm + 3.0, spacing, new.shape)
    sub = new[box]
    rel = (np.indices(sub.shape).reshape(3, -1).T + lo - center) * np.asarray(spacing, float)
    along = (rel @ direction).reshape(sub.shape)
    perp = np.linalg.norm(rel - (rel @ direction)[:, None] * direction, axis=1).reshape(sub.shape)
    near_axis = sub & (perp <= radius_mm + 1.0)
    before = near_axis & (along < -length_mm / 2) & (along >= -length_mm / 2 - side_mm)
    after = near_axis & (along >= length_mm / 2) & (along < length_mm / 2 + side_mm)
    if not before.any() or not after.any():
        return False
    labels = label_pieces(new)[0][box]
    return not set(np.unique(labels[before])) & set(np.unique(labels[after]))


def _direction(skel_pts, center, spacing, radius_mm):
    """Local vessel direction (unit vector, mm space): main axis of nearby centerline voxels."""
    p = skel_pts * np.asarray(spacing, float)
    c = np.asarray(center) * np.asarray(spacing, float)
    near = p[np.linalg.norm(p - c, axis=1) <= radius_mm]
    if len(near) < 3:
        raise ValueError("too few centerline voxels to estimate the vessel direction")
    _, _, vt = np.linalg.svd(near - near.mean(axis=0))
    return vt[0]


# --- missing branch ----------------------------------------------------------------------------


def remove_branch(mask, spacing, rng, min_length_mm=10.0, avoid=(), min_separation_mm=15.0,
                  target=None, min_target_fraction=0.8):
    """Remove one terminal branch (a segment that ends in a tip), chosen at random.

    Every mask voxel belongs to its nearest centerline voxel; the voxels belonging to the chosen
    segment are removed. With a target, only branches that lie mostly (min_target_fraction of their
    centerline) inside it are eligible. Returns (new mask, Fault).
    """
    mask = np.asarray(mask) > 0
    target = _check_target(target, mask)
    graph = analyze(mask)
    choices = []
    for seg in graph.terminal_segments():
        pts = graph.segment_points(seg)
        length = segment_length_mm(pts, spacing)
        if (length >= min_length_mm
                and _in_target(pts, target).mean() >= min_target_fraction
                and _far_from(pts, avoid, spacing, min_separation_mm).all()):
            choices.append((seg, pts, length))
    if not choices:
        raise ValueError(f"no terminal branch of at least {min_length_mm} mm away from other faults")

    box = ndimage.find_objects(mask.astype(np.uint8))[0]
    _, nearest = ndimage.distance_transform_edt(
        ~graph.skeleton[box], sampling=spacing, return_indices=True
    )
    owner = graph.segments[box][tuple(nearest)]
    before = count_pieces(mask)
    sp = np.asarray(spacing, float)
    for k in rng.permutation(len(choices)):
        seg, pts, length = choices[k]
        region = np.zeros(mask.shape, bool)
        region[box] = mask[box] & (owner == seg)
        if target is not None:
            region &= target
        new = mask & ~region
        if count_pieces(new) != before:
            continue  # a missing branch must not cut the rest of the tree apart
        mm = pts * sp
        mid = pts[np.argmin(np.linalg.norm(mm - mm.mean(axis=0), axis=1))]
        tip = next(p for p in graph.endpoints if graph.segments[tuple(p)] == seg)
        far = pts[np.argmax(np.linalg.norm((pts - tip) * sp, axis=1))]
        fault = Fault("missing_branch", tuple(int(v) for v in mid), round(length, 2), int(region.sum()),
                      0, True, {"ends_vox": [[int(v) for v in tip], [int(v) for v in far]]})
        return new, fault
    raise ValueError("every candidate branch removal would split the rest of the tree")


# --- stray piece -------------------------------------------------------------------------------


def add_stray_piece(mask, spacing, rng, radius_mm=2.0, distance_mm=(4.0, 12.0),
                    avoid=(), min_separation_mm=15.0, max_tries=50, target=None):
    """Add a small ball near (but not touching) the vessel, like a stray bit of a vein or bone.

    With a target, the ball is placed next to the target vessels. Returns (new mask, Fault).
    """
    mask = np.asarray(mask) > 0
    target = _check_target(target, mask)
    sp = np.asarray(spacing, float)
    pts = np.argwhere(centerline(mask))
    pts = pts[_in_target(pts, target)]
    if len(pts) == 0:
        raise ValueError("the target has no centerline to place a stray piece next to")
    before = count_pieces(mask)
    for _ in range(max_tries):
        p = pts[rng.integers(len(pts))]
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        dist = float(rng.uniform(*distance_mm))
        offset = local_radius_mm(mask, spacing, p) + dist + radius_mm
        c = np.round((p * sp + u * offset) / sp).astype(int)
        if np.any(c < 0) or np.any(c >= mask.shape) or not _far_from(c[None], avoid, spacing, min_separation_mm)[0]:
            continue
        box, lo = _box(c, radius_mm + 2 * sp.max(), spacing, mask.shape)
        rel = (np.indices(mask[box].shape).reshape(3, -1).T + lo - c) * sp
        ball = (np.linalg.norm(rel, axis=1) <= radius_mm).reshape(mask[box].shape)
        if not ball.any() or (ndimage.binary_dilation(ball, structure=_TOUCH) & mask[box]).any():
            continue  # empty, or touching the vessel
        new = mask.copy()
        new[box] |= ball
        fault = Fault("stray_piece", tuple(int(v) for v in c), 2 * radius_mm, int(ball.sum()),
                      count_pieces(new) - before, True, {"distance_mm": round(dist, 2)})
        return new, fault
    raise ValueError(f"could not place a stray piece in {max_tries} tries")


# --- side swap ---------------------------------------------------------------------------------


def swap_sides(labels, a, b):
    """Swap two labels in a label map (e.g. 2 = right carotid, 3 = left). Returns (new labels, Fault)."""
    labels = np.asarray(labels)
    ia, ib = labels == a, labels == b
    if not ia.any() or not ib.any():
        raise ValueError(f"labels {a} and {b} must both be present")
    new = labels.copy()
    new[ia], new[ib] = b, a
    return new, Fault("side_swap", None, 0.0, int(ia.sum() + ib.sum()), 0, True, {"labels": [a, b]})


# --- shared helpers ----------------------------------------------------------------------------


def local_radius_mm(mask, spacing, center, search_mm=15.0):
    """Vessel radius at a centerline voxel: distance (mm) to the nearest background voxel."""
    box, lo = _box(center, search_mm, spacing, mask.shape)
    dist = ndimage.distance_transform_edt(mask[box], sampling=spacing)
    return float(dist[tuple(np.asarray(center) - lo)])


def _check_target(target, mask):
    """None stays None (whole mask allowed); otherwise a bool array the same shape as the mask."""
    if target is None:
        return None
    target = np.asarray(target) > 0
    if target.shape != mask.shape:
        raise ValueError(f"target shape {target.shape} does not match mask shape {mask.shape}")
    return target


def _in_target(points, target):
    """For each voxel coordinate: True if it lies in the target (always True without a target)."""
    if target is None:
        return np.ones(len(points), bool)
    return target[tuple(np.asarray(points).T)] if len(points) else np.zeros(0, bool)


def _box(center, half_mm, spacing, shape):
    """Slices for a box of +-half_mm around center (clipped to the volume) and its lower corner."""
    half = np.ceil(half_mm / np.asarray(spacing, float)).astype(int)
    lo = np.maximum(np.asarray(center) - half, 0)
    hi = np.minimum(np.asarray(center) + half + 1, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)), lo


def _far_from(points, others, spacing, min_mm):
    """For each point: True if it is at least min_mm from every point in `others`."""
    others = np.asarray(others, float).reshape(-1, 3)
    if len(others) == 0 or min_mm <= 0:
        return np.ones(len(points), bool)
    sp = np.asarray(spacing, float)
    d = np.linalg.norm(points[:, None, :] * sp - others[None, :, :] * sp, axis=2)
    return d.min(axis=1) >= min_mm
