"""Rough flow impact of a stretch of vessel: the pressure drop a CFD model would see there.

This is a back-of-the-envelope estimate, not CFD. It turns a centerline's radius profile into a
pressure drop at a fixed flow, so a repair mistake can be put in units a CFD person cares about:
a bridge that is too thin adds a false narrowing (an extra pressure drop), and a blockage that was
filled lets flow through a vessel that carries none.

Two terms, the usual 1D model of flow through a narrowing (Young & Tsai 1973; Seeley & Young 1976):
    viscous     sum of 8 mu Q ds / (pi r^4) along the stretch (Poiseuille, steady, rigid tube)
    expansion   Kt rho/2 U0^2 (A0/Amin - 1)^2, the loss as the jet leaves the narrowest point,
                with Kt = 1.52, A0 the area at the stretch's ends and U0 = Q/A0
Defaults: blood viscosity 3.5 mPa s, density 1060 kg/m3, flow 4 mL/s (about 250 mL/min, a typical
internal carotid flow at rest). The numbers are for comparing the model with the truth on the same
stretch; they are not a clinical gradient.
"""

from __future__ import annotations

import numpy as np

MU = 0.0035  # Pa s
RHO = 1060.0  # kg/m3
KT = 1.52
Q_ML_S = 4.0
PA_PER_MMHG = 133.322


def pressure_drop(radius_mm, step_mm, q_ml_s: float = Q_ML_S, r0_mm: float | None = None) -> dict:
    """Pressure drop (mmHg) along a radius profile.

    radius_mm: radii at the points, in order; step_mm: distances between neighbouring points
    (one fewer than the radii). r0_mm: the vessel's normal radius; default the median of the
    profile's first and last 3 points. Radii are smoothed with a 3-point median first (a single
    voxel of the distance map can be a voxel off).
    """
    r = np.asarray(radius_mm, float)
    ds = np.asarray(step_mm, float)
    if len(r) < 2 or len(ds) != len(r) - 1:
        raise ValueError("need at least 2 radii and one step between each pair")
    if len(r) >= 3:
        padded = np.concatenate([r[:1], r, r[-1:]])
        r = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
    r = np.maximum(r, 0.1) / 1000.0  # m; never divide by zero
    q = q_ml_s * 1e-6  # m3/s
    r_mid = (r[:-1] + r[1:]) / 2
    viscous = float(np.sum(8 * MU * q * (ds / 1000.0) / (np.pi * r_mid ** 4)))
    if r0_mm is None:
        ends = np.concatenate([r[:3], r[-3:]])
        r0 = float(np.median(ends))
    else:
        r0 = r0_mm / 1000.0
    a0, amin = np.pi * r0 ** 2, np.pi * float(r.min()) ** 2
    u0 = q / a0
    expansion = KT * RHO / 2 * u0 ** 2 * (a0 / amin - 1) ** 2 if amin < a0 else 0.0
    return {"viscous_mmHg": round(viscous / PA_PER_MMHG, 3),
            "expansion_mmHg": round(expansion / PA_PER_MMHG, 3),
            "total_mmHg": round((viscous + expansion) / PA_PER_MMHG, 3),
            "min_radius_mm": round(float(r.min()) * 1000, 2), "normal_radius_mm": round(r0 * 1000, 2)}


def stretch(tree, region, margin_mm: float = 5.0):
    """(radii, steps) of the tree's centerline through `region` (a boolean mask), with `margin_mm`
    of vessel on each side. Uses the segment with the most points in the region; None if none."""
    sp = np.asarray(tree.spacing, float)
    best, best_n = None, 0
    for seg in tree.segments:
        pts = np.asarray(seg.points_vox, int).reshape(-1, 3)
        if not len(pts):
            continue
        inside = region[tuple(pts.T)]
        if inside.sum() > best_n:
            best, best_n = (seg, pts, inside), int(inside.sum())
    if best is None:
        return None
    seg, pts, inside = best
    steps = np.linalg.norm(np.diff(pts, axis=0) * sp, axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    idx = np.flatnonzero(inside)
    lo, hi = along[idx[0]] - margin_mm, along[idx[-1]] + margin_mm
    keep = np.flatnonzero((along >= lo) & (along <= hi))
    if len(keep) < 2:
        return None
    return list(np.asarray(seg.radius_mm, float)[keep]), list(steps[keep[0]:keep[-1]])
