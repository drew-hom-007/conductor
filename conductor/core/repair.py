"""Repair a vessel mask from QC findings, then check the result with QC again.

Each repair does one clearly defined thing, so a person can review it:

    gap             bridge: fill the anatomy map's artery between the two ends where it joins them,
                    otherwise a straight tube as wide as the vessel, narrower only where the CT's bright
                    lumen really narrows (a stenosis inside the gap). An unsure gap is bridged only
                    if the CT along that path is clearly bright (conductor.core.ct_path), or, when the
                    anatomy path isn't, the straight line between the ends is (then it is bridged
                    straight); else it is queued for a person, since a half-dark break may be a
                    blocked artery.
    stray_piece     delete the piece at the finding's location
    missing_branch  add the anatomy map's structure (only with an anatomy map; otherwise left alone)
    occlusion       never filled: a blocked artery has no lumen to segment. Left for a clinician.

repair_and_verify() applies a list of findings and re-runs QC on the result, so every repair is
checked before anyone sees it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from conductor.core.cldice import centerline
from conductor.core.connectivity import label_pieces
from conductor.core.ct_path import (CLEAR_RATIO, DARK_FRACTION, binned_ratios, bright_width, clearly_bright, describe,
                                    line_points, vessel_hu)
from conductor.core.qc import Finding, QCReport, check_mask


@dataclass
class RepairLog:
    actions: list[dict] = field(default_factory=list)  # one per finding: what was done (or why not)
    after: QCReport | None = None  # QC on the repaired mask

    @property
    def voxels_added(self) -> int:
        return sum(a.get("voxels_added", 0) for a in self.actions)

    @property
    def voxels_removed(self) -> int:
        return sum(a.get("voxels_removed", 0) for a in self.actions)


NARROWING_RATIO = 0.7  # bright lumen under this fraction of the ends' = a real narrowing to keep
# (plain gaps read 0.77-1.1 on the public sets: a straight line that drifts off a curving vessel reads low)


def bridge(mask, spacing, a, b, radius_mm=None, allowed=None, info: dict | None = None, image=None,
           ref_hu=None, narrowing_ratio=NARROWING_RATIO) -> tuple[np.ndarray, int]:
    """Fill a tube from voxel a to voxel b, as wide as the vessel (or `radius_mm`). Only adds voxels.

    Without `radius_mm`, the target width is the thinner end's vessel radius, measured 2-8 mm back from
    the end (see end_radius): right at a cut the vessel tapers, and a bridge as thin as that is a false
    narrowing. A tube drawn at an angle through the voxel grid comes out thinner than its nominal radius,
    so it is widened step by step (up to half a voxel) until the width its own centerline reports
    matches the target.

    With the CT (`image`, and `ref_hu`, the vessel's brightness), the bridge also follows how wide the
    bright lumen is along the path (ct_path.bright_width): where it is under `narrowing_ratio` of the
    lumen just beyond the ends, the vessel really narrows there (a stenosis is still bright), so the
    bridge narrows by the same fraction instead of filling it at full width. It never gets wider than
    the end-radius target, so a plain gap is still filled at full width.

    `allowed` (e.g. the mask plus the anatomy map's artery, grown by a voxel) is where the vessel can be:
    a widening step that adds voxels outside it is not taken, so a straight bridge across a curve stops
    growing where it would cut the corner. Without `allowed`, the bridge is not widened past the
    grid-aligned radius (it may come out a little thin). `info`, if given, receives what was decided.
    Returns (new mask, voxels added).
    """
    mask = np.asarray(mask) > 0
    sp = np.asarray(spacing, float)
    a, b = np.asarray(a), np.asarray(b)
    if radius_mm is not None:
        return _tube(mask, sp, a, b, max(radius_mm, float(sp.max())))
    target = min(end_radius(mask, sp, a, corrected=False), end_radius(mask, sp, b, corrected=False))
    step = float(sp.mean())
    # search only a voxel past the vessel's own width: a wider net takes in bright neighbours (a vein, the
    # next artery) on every slab, which hides a narrowing
    ct = bright_width(image, sp, a, b, ref_hu, search_mm=target + float(sp.max()))
    scale = None
    # Trusted only if it reads full width at both cut ends, where the vessel is known to be there at full
    # width; a short path at an angle to the vessel (e.g. at a branch origin) cuts it obliquely and reads low.
    trusted = ct is not None and min(ct["ratio"][0], ct["ratio"][-1]) >= narrowing_ratio
    if trusted and ct["ratio"].min() < narrowing_ratio:
        scale = (ct["t_mm"], np.where(ct["ratio"] < narrowing_ratio, ct["ratio"], 1.0))
    goal = target if scale is None else target * float(np.median(scale[1]))  # what the centerline should report
    steps = (-EDGE_CORRECTION, 0.0, 0.15, 0.3, 0.5) if allowed is not None else (-EDGE_CORRECTION,)
    best, outside0, width, why = None, None, None, "no anatomy map: not widened past the grid-aligned radius"
    for extra in steps:
        if scale is None:
            radius = max(target + extra * step, float(sp.max()))
        else:  # per point along the path: the CT's fraction of the target, then the same grid correction
            radius = lambda t, e=extra: np.maximum(target * np.interp(t, *scale) + e * step, float(sp.max()))  # noqa: E731
        new, added = _tube(mask, sp, a, b, radius)
        if allowed is not None:
            outside = int((new & ~mask & ~allowed).sum())
            if outside0 is None:
                outside0 = outside
            elif outside > outside0:
                why = "widening stopped where it would leave the anatomy map's artery"
                break
        best = (new, added)
        width = _bridge_width(new, mask, sp, a, b)
        if width >= goal - 0.05 * step:
            why = "as wide as the vessel"
            break
    if info is not None:
        info.update(target_radius_mm=round(target, 2), bridge_radius_mm=None if width is None else round(width, 2),
                    width=why, thin=width is not None and width < goal - 0.25 * step)
        if ct is not None:
            info["ct_narrowest"] = round(float(ct["ratio"].min()), 2)  # bright lumen vs the ends'
            if not trusted:
                info["ct_width"] = "not used: the CT width reads low at a cut end (path at an angle to the vessel)"
        if scale is not None:
            k = float(scale[1].min())
            info.update(narrowed_to_mm=round(max(target * k, float(sp.max())), 2),
                        width=f"{why}; narrowed to {k:.2f}x where the CT's bright lumen narrows")
    return best


def _tube(mask, sp, a, b, radius_mm):
    """A tube from a to b; `radius_mm` is a number, or a function of the distance (mm) along a -> b."""
    r_of = radius_mm if callable(radius_mm) else None
    r_max = float(np.max(r_of(np.linspace(0, np.linalg.norm((b - a) * sp), 50)))) if r_of else radius_mm
    lo = np.maximum(np.minimum(a, b) - np.ceil(r_max / sp).astype(int) - 1, 0)
    hi = np.minimum(np.maximum(a, b) + np.ceil(r_max / sp).astype(int) + 2, mask.shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    pts = (np.indices(mask[box].shape).reshape(3, -1).T + lo) * sp
    pa, pb = a * sp, b * sp
    d = pb - pa
    t = np.clip((pts - pa) @ d / max(d @ d, 1e-9), 0.0, 1.0)
    r = radius_mm if r_of is None else r_of(t * float(np.linalg.norm(d)))
    tube = (np.linalg.norm(pts - (pa + t[:, None] * d), axis=1) <= r).reshape(mask[box].shape)
    new = mask.copy()
    added = int((tube & ~mask[box]).sum())
    new[box] |= tube
    return new, added


def _bridge_width(new, old, sp, a, b) -> float:
    """Median distance-transform radius (mm) on the centerline of the added stretch: the same number a
    centerline tree will report for it."""
    pad = 8
    lo = np.maximum(np.minimum(a, b) - pad, 0)
    hi = np.minimum(np.maximum(a, b) + pad + 1, new.shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    sub, added = new[box], new[box] & ~old[box]
    dist = ndimage.distance_transform_edt(sub, sampling=sp)
    pts = np.argwhere(centerline(sub) & added)
    return float(np.median(dist[tuple(pts.T)])) if len(pts) else _axis_width(new, sp, a, b)


def _axis_width(mask, sp, a, b) -> float:
    """Median radius (mm) along the middle third of the a -> b axis: at each sample, the largest
    distance-transform value within one voxel (the ridge, where a centerline would run)."""
    lo = np.maximum(np.minimum(a, b) - 8, 0)
    hi = np.minimum(np.maximum(a, b) + 9, mask.shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    dist = ndimage.maximum_filter(ndimage.distance_transform_edt(mask[box], sampling=sp), size=3)
    t = np.linspace(1 / 3, 2 / 3, 7)
    vox = np.round(a + t[:, None] * (b - a)).astype(int) - lo
    return float(np.median(dist[tuple(vox.T)]))


def remove_piece(mask, location) -> tuple[np.ndarray, int]:
    """Delete the piece containing `location` (or the nearest piece). Returns (new mask, voxels removed).

    Refuses (removes nothing) if that piece is the largest one: a stray is never the main tree.
    """
    mask = np.asarray(mask) > 0
    labels, n = label_pieces(mask)
    loc = tuple(int(v) for v in location)
    i = labels[loc]
    if i == 0:
        _, idx = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        i = labels[tuple(idx[:, loc[0], loc[1], loc[2]])]
    sizes = np.bincount(labels.ravel())
    if i == int(np.argmax(sizes[1:])) + 1:
        return mask, 0
    piece = labels == i
    return mask & ~piece, int(piece.sum())


def add_structure(mask, structure) -> tuple[np.ndarray, int]:
    """Add an anatomy structure's voxels to the mask. Returns (new mask, voxels added)."""
    mask = np.asarray(mask) > 0
    added = int((structure & ~mask).sum())
    return mask | structure, added


def repair_and_verify(mask, spacing, findings: list[Finding], image=None, affine=None, anatomy=None,
                      sure_only=False, clear_ratio=CLEAR_RATIO, **qc_options) -> tuple[np.ndarray, RepairLog]:
    """Apply every finding's repair, then run QC again on the result.

    sure_only: repair only findings without doubts; unsure ones are left as they are and queued for a
    person (or an agent), with their doubts in the log.
    An unsure gap is bridged only if the CT along the path it would be filled on is clearly bright
    (median at least `clear_ratio` of the vessel, no 2 mm stretch below QC's dark cutoff). If that path is
    the anatomy map's artery and it isn't clearly bright, the straight line between the ends is checked
    too, and bridged if it is. Otherwise the gap is queued for a person: a half-dark break may be a
    blocked artery.
    """
    new = np.asarray(mask) > 0
    dark = qc_options.get("dark_fraction", DARK_FRACTION)
    ref_hu = vessel_hu(new, image)
    log = RepairLog()
    artery = None if anatomy is None else anatomy.mask_of("artery")
    allowed = None if artery is None else ndimage.binary_dilation(artery)
    # Deletions first, so a stray can't be bridged into by a later repair.
    order = sorted(findings, key=lambda f: {"stray_piece": 0, "gap": 1, "missing_branch": 2}.get(f.kind, 3))
    for f in order:
        action = {"finding": f.kind, "location_vox": f.location_vox}
        if sure_only and not f.sure:
            action.update(done="not repaired: unsure, queued for review", doubts=f.doubts)
        elif f.kind == "stray_piece" and f.location_vox is not None:
            new, n = remove_piece(new, f.location_vox)
            action.update(done="deleted piece" if n else "refused: that piece is the main tree",
                          voxels_removed=n)
        elif f.kind == "gap" and "tips_vox" in f.evidence:
            a, b = (np.asarray(t) for t in f.evidence["tips_vox"])
            filled = None if artery is None else fill_along_artery(new, spacing, artery, a, b)
            width = {}
            if filled is not None:  # the anatomy map's own piece of vessel: its real path and width
                path, (draft, n) = "anatomy", filled
                pts = np.argwhere(draft & ~new)
            else:
                path = "straight"
                ref = f.evidence.get("nearby_vessel_hu") or ref_hu
                draft, n = bridge(new, spacing, a, b, allowed=None if allowed is None else allowed | new, info=width,
                                  image=image, ref_hu=ref)
                pts = line_points(new, spacing, a, b)
            # An unsure gap may be a half-dark occlusion: bridge it only if the CT along the path that
            # would be filled is clearly bright (the same rule the agent's tools enforce).
            profile, why = None, ""
            if f.doubts:
                ref = f.evidence.get("nearby_vessel_hu") or ref_hu
                profile = None if image is None else binned_ratios(pts, a, b, spacing, image, ref)
                if path == "anatomy" and image is not None and not clearly_bright(profile, clear_ratio, dark):
                    # The map's artery can run partly outside the lumen, which reads as a dark stretch. If the
                    # straight line between the ends is clearly bright, contrast flows there: bridge it straight.
                    # A blocked artery is dark along both.
                    line = binned_ratios(line_points(new, spacing, a, b), a, b, spacing, image, ref)
                    if clearly_bright(line, clear_ratio, dark):
                        action["anatomy_ct_profile"] = profile
                        path, profile, why = "straight", line, ": the anatomy path has a dark stretch, the straight line is clearly bright"
                        draft, n = bridge(new, spacing, a, b, allowed=None if allowed is None else allowed | new, info=width,
                                          image=image, ref_hu=ref)
            if f.doubts and not clearly_bright(profile, clear_ratio, dark):
                action.update(done=f"not repaired: unsure gap, CT along the {path} path {describe(profile, clear_ratio, dark)}"
                                   ": queued for review", doubts=f.doubts, ct_profile=profile)
            else:
                new = draft
                action.update(done=f"bridged ({path}{why})", voxels_added=n, **({"width": width} if width else {}),
                              **({"ct_profile": profile} if profile else {}))
        elif f.kind == "missing_branch" and anatomy is not None and "structure" in f.evidence:
            s = anatomy.structure(f.evidence["structure"])
            if s is None:
                action.update(done="not repaired: structure not in anatomy map")
            else:
                new, n = add_structure(new, s)
                action.update(done=f"added {f.evidence['structure']} from anatomy map", voxels_added=n)
        elif f.kind == "occlusion":
            action.update(done="not repaired: possible occlusion, needs a clinician")
        else:
            action.update(done="not repaired: no automatic repair for this finding")
        log.actions.append(action)
    log.after = check_mask(new, spacing, image=image, affine=affine, anatomy=anatomy, **qc_options)
    return new, log


def fill_along_artery(mask, spacing, artery, a, b, max_extra_mm=6.0):
    """Fill a gap with the anatomy map's own artery between the two ends, if that joins them.

    The candidate voxels are the map's artery outside the mask that touch the pieces holding a and b,
    within (half the gap + `max_extra_mm`) of the gap's middle, so a long stretch of some other artery
    isn't pulled in. Returns (new mask, voxels added), or None when the map doesn't join the two ends
    there (then a straight bridge is the fallback).
    """
    mask = np.asarray(mask) > 0
    sp = np.asarray(spacing, float)
    a, b = np.asarray(a), np.asarray(b)
    half = float(np.linalg.norm((a - b) * sp)) / 2 + max_extra_mm
    mid = (a + b) / 2
    pad = np.ceil(half / sp).astype(int) + 2
    lo = np.maximum(np.floor(mid).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(mid).astype(int) + pad + 1, mask.shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    sub = mask[box]
    rel = (np.indices(sub.shape).reshape(3, -1).T + lo - mid) * sp
    near = (np.linalg.norm(rel, axis=1) <= half).reshape(sub.shape)
    cand = np.asarray(artery)[box] & ~sub & near
    if not cand.any():
        return None
    pieces, _ = label_pieces(mask)
    pa, pb = pieces[tuple(a)], pieces[tuple(b)]
    if not pa or not pb or pa == pb:
        return None
    comps, n = ndimage.label(cand)
    touch = ndimage.binary_dilation(sub, iterations=1)
    keep = np.zeros(sub.shape, bool)
    for c in range(1, n + 1):
        comp = comps == c
        ring = ndimage.binary_dilation(comp, iterations=1) & touch & sub
        if {pa, pb} <= set(np.unique(pieces[box][ring])):
            keep |= comp
    if not keep.any():
        return None
    new = mask.copy()
    new[box] |= keep
    joined, _ = label_pieces(new)
    if joined[tuple(a)] != joined[tuple(b)]:
        return None
    return new, int(keep.sum())


EDGE_CORRECTION = 0.15  # voxels: a distance-transform radius reaches the first voxel outside the vessel


def end_radius(mask, spacing, p, back_mm=(2.0, 8.0), corrected=True) -> float:
    """The vessel's radius (mm) at end p: the median distance-transform radius of its centerline 2-8 mm
    back from p (corrected: minus EDGE_CORRECTION voxels, the nominal radius of a grid-aligned tube that
    fills the vessel and no more). Falls back to the radius at p when there is no centerline there."""
    mask = np.asarray(mask) > 0
    sp = np.asarray(spacing, float)
    p = np.asarray(p)
    half = np.ceil((back_mm[1] + 4.0) / sp).astype(int)
    lo = np.maximum(p - half, 0)
    hi = np.minimum(p + half + 1, mask.shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    sub = mask[box]
    labels, _ = ndimage.label(sub)
    own = labels == labels[tuple(p - lo)] if labels[tuple(p - lo)] else sub
    dist = ndimage.distance_transform_edt(sub, sampling=sp)
    pts = np.argwhere(centerline(own))
    if len(pts):
        d = np.linalg.norm((pts - (p - lo)) * sp, axis=1)
        pts = pts[(d >= back_mm[0]) & (d <= back_mm[1])]
    if not len(pts):
        return _radius_at(mask, sp, p)
    r = float(np.median(dist[tuple(pts.T)])) - (EDGE_CORRECTION * float(sp.mean()) if corrected else 0.0)
    return max(r, float(sp.min()))


def _radius_at(mask, sp, p) -> float:
    """Distance (mm) from voxel p to the nearest background voxel, measured in a small box around p."""
    half = np.ceil(15.0 / sp).astype(int)
    lo = np.maximum(p - half, 0)
    hi = np.minimum(p + half + 1, mask.shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    dist = ndimage.distance_transform_edt(mask[box], sampling=sp)
    return float(dist[tuple(p - lo)])
