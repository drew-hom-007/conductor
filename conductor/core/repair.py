"""Repair a vessel mask from QC findings, then check the result with QC again.

Each repair does one clearly defined thing, so a person can review it:

    gap             bridge: fill a tube between the two tips, as wide as the thinner end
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

from conductor.core.connectivity import label_pieces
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


def bridge(mask, spacing, a, b, radius_mm=None) -> tuple[np.ndarray, int]:
    """Fill a tube from voxel a to voxel b. Radius: the thinner of the two ends (or `radius_mm`).

    Only adds voxels. Returns (new mask, voxels added).
    """
    mask = np.asarray(mask) > 0
    sp = np.asarray(spacing, float)
    a, b = np.asarray(a), np.asarray(b)
    if radius_mm is None:
        radius_mm = min(_radius_at(mask, sp, a), _radius_at(mask, sp, b))
    radius_mm = max(radius_mm, float(sp.max()))  # at least one voxel, or the tube can't connect
    lo = np.maximum(np.minimum(a, b) - np.ceil(radius_mm / sp).astype(int) - 1, 0)
    hi = np.minimum(np.maximum(a, b) + np.ceil(radius_mm / sp).astype(int) + 2, mask.shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    pts = (np.indices(mask[box].shape).reshape(3, -1).T + lo) * sp
    pa, pb = a * sp, b * sp
    d = pb - pa
    t = np.clip((pts - pa) @ d / max(d @ d, 1e-9), 0.0, 1.0)
    tube = (np.linalg.norm(pts - (pa + t[:, None] * d), axis=1) <= radius_mm).reshape(mask[box].shape)
    new = mask.copy()
    added = int((tube & ~mask[box]).sum())
    new[box] |= tube
    return new, added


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
                      sure_only=False, **qc_options) -> tuple[np.ndarray, RepairLog]:
    """Apply every finding's repair, then run QC again on the result.

    sure_only: repair only findings without doubts; unsure ones are left as they are and queued for a
    person (or an agent), with their doubts in the log.
    """
    new = np.asarray(mask) > 0
    log = RepairLog()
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
            a, b = f.evidence["tips_vox"]
            new, n = bridge(new, spacing, a, b)
            action.update(done="bridged", voxels_added=n)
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


def _radius_at(mask, sp, p) -> float:
    """Distance (mm) from voxel p to the nearest background voxel, measured in a small box around p."""
    half = np.ceil(15.0 / sp).astype(int)
    lo = np.maximum(p - half, 0)
    hi = np.minimum(p + half + 1, mask.shape)
    box = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    dist = ndimage.distance_transform_edt(mask[box], sampling=sp)
    return float(dist[tuple(p - lo)])
