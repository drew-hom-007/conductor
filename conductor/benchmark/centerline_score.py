"""Score a centerline tree against the clean reference's tree, and against the answer key.

Coverage, in both directions, with a distance tolerance (default max(2 mm, 1.5 voxels)):
    recall     share of the reference tree's points with a tree point within the tolerance
    precision  share of the tree's points with a reference point within the tolerance
    radius_error_mm   median |radius - reference radius| over the matched reference points
    bridged_radius_error_mm  median (radius - reference radius) over bridged points only, signed:
                      below 0 means the repair is thinner than the vessel (a false narrowing)
The reference tree is built from the clean mask minus any occluded stretch: a blocked artery should
have no centerline, so a tree that runs through it loses precision and is flagged.

Per fault in the answer key:
    gap               "tagged" if bridged points lie in the gap, "untagged" if the tree crosses it
                      without saying it was bridged, "open" if it doesn't cross it
    occlusion         "stops, tagged" / "stops" / "runs through" (the last is the dangerous one)
    missing/truncated share of the removed branch's reference centerline that is back
Flow impact (conductor.core.flow), for gaps the tree crosses and occlusions it runs through:
    dp_model_mmHg     pressure drop through the stretch in the tree, at a typical carotid flow
    dp_true_mmHg      the same through the true vessel (None for an occlusion: it carries no flow)
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from conductor.benchmark.case import AnswerKey
from conductor.core.centerline_tree import BRIDGED, OCCLUSION_END, CenterlineTree, extract_tree
from conductor.core.flow import pressure_drop, stretch


def reference_tree(reference, broken, key: AnswerKey) -> tuple[CenterlineTree, np.ndarray, np.ndarray]:
    """(tree of the reference minus occluded stretches, occluded mask, removed mask)."""
    reference, broken = np.asarray(reference) > 0, np.asarray(broken) > 0
    removed, _ = ndimage.label(reference & ~broken)
    occluded = np.zeros_like(reference)
    for f in key.faults:
        if f.kind == "occlusion" and removed[f.center_vox]:
            occluded |= removed == removed[f.center_vox]
    return extract_tree(reference & ~occluded, key.spacing), occluded, removed


def score_tree(tree: CenterlineTree, ref: CenterlineTree, key: AnswerKey, occluded, removed,
               tol_mm: float | None = None) -> dict:
    sp = np.asarray(key.spacing, float)
    tol = tol_mm if tol_mm is not None else max(2.0, 1.5 * float(sp.max()))
    pts, rad, tags = tree.points()
    rpts, rrad, _ = ref.points()
    out = {"tree_length_mm": round(tree.length_mm, 1), "ref_length_mm": round(ref.length_mm, 1),
           "bridged_mm": round(tree.bridged_mm, 1), "pieces": tree.pieces}
    if not len(pts) or not len(rpts):
        return {**out, "recall": 0.0, "precision": 0.0, "radius_error_mm": None, "faults": []}
    d_ref, i_ref = cKDTree(pts * sp).query(rpts * sp)
    d_tree, _ = cKDTree(rpts * sp).query(pts * sp)
    matched = d_ref <= tol
    out.update(recall=round(float(matched.mean()), 3), precision=round(float((d_tree <= tol).mean()), 3),
               radius_error_mm=round(float(np.median(np.abs(rad[i_ref[matched]] - rrad[matched]))), 2)
               if matched.any() else None)

    bridged = pts[[t == BRIDGED for t in tags]]
    # How wide the repaired stretches are, against the true vessel there (a too-thin bridge = a false narrowing).
    is_b = np.asarray([t == BRIDGED for t in tags])
    if is_b.any():
        d_b, i_b = cKDTree(rpts * sp).query(pts[is_b] * sp)
        ok = d_b <= tol
        out["bridged_radius_error_mm"] = (round(float(np.median(rad[is_b][ok] - rrad[i_b[ok]])), 2)
                                          if ok.any() else None)  # signed: below 0 = thinner than the vessel
    else:
        out["bridged_radius_error_mm"] = None
    stops = np.asarray([n.vox for n in tree.nodes if n.tag == OCCLUSION_END], float).reshape(-1, 3)
    faults = []
    for f in key.faults:
        c = np.asarray(f.center_vox, float)
        near = lambda p, mm: len(p) and bool((np.linalg.norm((p - c) * sp, axis=1) <= mm).any())  # noqa: E731
        flow = {}
        if f.kind == "gap" and removed[f.center_vox]:
            region = ndimage.binary_dilation(removed == removed[f.center_vox], iterations=1)
            crosses = bool(region[tuple(pts.T)].any())
            tagged = bool(len(bridged)) and bool(region[tuple(bridged.T)].any())
            result = "tagged" if tagged else ("untagged" if crosses else "open")
            if crosses:
                flow = {"dp_model_mmHg": _dp(tree, region), "dp_true_mmHg": _dp(ref, region)}
        elif f.kind == "occlusion":
            through = bool(occluded[tuple(pts.T)].any())
            result = "runs through" if through else ("stops, tagged" if near(stops, 15.0) else "stops")
            if through:
                flow = {"dp_model_mmHg": _dp(tree, occluded), "dp_true_mmHg": None}
        elif f.kind in ("missing_branch", "truncated_branch") and removed[f.center_vox]:
            lost = removed == removed[f.center_vox]
            in_lost = lost[tuple(rpts.T)]
            result = round(float(matched[in_lost].mean()), 3) if in_lost.any() else None
        else:
            continue
        faults.append({"fault": f.kind, "result": result, **flow})
    out["faults"] = faults
    return out


def _dp(tree: CenterlineTree, region) -> float | None:
    """Pressure drop (mmHg) through the part of the tree in `region`, or None if the tree isn't there."""
    s = stretch(tree, region)
    return pressure_drop(*s)["total_mmHg"] if s else None
