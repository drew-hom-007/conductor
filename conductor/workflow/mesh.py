"""CFD surfaces for every repaired case of a run, checked, and scored against the clean reference.

    <bench>/runs/<run>/<repaired dir>/mesh[_<region>]/<case>.stl, <case>_wall.stl, <case>_inlet.stl, <case>_outlet_*.stl,
                                           <case>.vtp, <case>_mesh.json, mesh_scores.csv

Uses the stored repaired masks and QC reports (no repair is redone); the centerline tree is rebuilt with
CenterlineStage, then MeshStage builds and checks the surface. With an answer key, the surface is compared
with the clean reference mask (minus any occluded stretch): distance from the surface to the reference's
wall (median and 95th percentile, mm), and on bridged faces the signed distance (below 0 = the surface lies
inside the true wall there, a false narrowing), and at a narrowing inside a gap the signed distance over its
narrowest half (above 0 = wider than the real lumen: the narrowing was filled in).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from conductor.audit import AuditLog
from conductor.benchmark.case import AnswerKey, true_reference
from conductor.core.qc import QCReport
from conductor.core.surface import CLOSED_END, WALL, write_surface
from conductor.io import load_nifti
from conductor.pipeline import CenterlineStage, Context, MeshStage
from conductor.profile import load_profile
from conductor.workflow import case_folders, load_case


def run_mesh(bench: Path, run: str, repaired: str = "repaired", limit: int | None = None,
             region: list[str] | None = None) -> None:
    bench = Path(bench)
    run_dir = bench / "runs" / run
    config = json.loads((run_dir / "config.json").read_text())
    profile = load_profile(config.get("profile", {}).get("name", "carotid_cca"))
    src = run_dir / repaired
    out = src / ("mesh" if not region else "mesh_" + "+".join(region))
    out.mkdir(exist_ok=True)
    keys = bench / "keys"
    manifest = ({r["case_id"]: r for r in csv.DictReader(open(keys / "manifest.csv"))}
                if (keys / "manifest.csv").exists() else {})
    rows = []
    for folder in case_folders(bench):
        cid = folder.name
        if not (src / f"{cid}.nii.gz").exists():
            continue
        if limit is not None and len(rows) >= limit:
            break
        case = load_case(folder, config["anatomy"])
        report = QCReport.from_dict(json.loads((run_dir / f"{cid}.json").read_text()))
        mask = load_nifti(src / f"{cid}.nii.gz").data > 0
        ctx = Context(case=case, profile=profile, audit=AuditLog(None, cid), qc_report=report, mask=mask)
        cl = CenterlineStage().run(ctx)
        row = {"case_id": cid, "variant": manifest.get(cid, {}).get("variant", ""), "centerline": cl.status}
        if cl.status == "refuse":
            row.update(status="skipped", reasons="; ".join(cl.reasons))
            rows.append(row)
            print(f"{cid}: centerline refused, no surface ({'; '.join(cl.reasons)})", flush=True)
            continue
        r = MeshStage(region).run(ctx)
        row.update(status=r.status, reasons="; ".join(r.reasons), warnings="; ".join(r.warnings),
                   **{k: v for k, v in r.outputs.items() if k != "zones"})
        if ctx.surface is not None:
            write_surface(ctx.surface, out / cid)
            row.update(_cap_columns(ctx.surface))
            if cid in manifest and (keys / f"{cid}.json").exists():
                key = AnswerKey.from_json((keys / f"{cid}.json").read_text())
                reference = true_reference(load_nifti(keys / "references" / f"{manifest[cid]['subject']}.nii.gz").data, key)
                row.update(score_surface(ctx.surface, reference, case.mask > 0, key, case.affine))
        rows.append(row)
        print(f"{cid}: {r.status}" + (f" ({'; '.join(r.reasons)})" if r.reasons else ""), flush=True)
    if not rows:
        print(f"no repaired cases in {src}")
        return
    with open(out / "mesh_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    _summary(rows, src.name)


def _cap_columns(surf) -> dict:
    cut = [e for e in surf.ends if e.face_id]
    ratio = [e.cap_d_mm / (2 * e.radius_mm) for e in cut if e.radius_mm]
    return {"ends_cut": len(cut), "ends_closed": sum(e.kind == CLOSED_END for e in surf.ends),
            "inlet_d_mm": next((e.cap_d_mm for e in cut if e.zone == "inlet"), None),
            "cap_vs_centerline_d": round(float(np.median(ratio)), 2) if ratio else None,
            "cap_flat_mm": max((e.cap_flat_mm for e in cut), default=None)}


def score_surface(surf, reference, broken, key: AnswerKey, affine) -> dict:
    """Wall distance from the surface to the clean reference (minus occluded stretches), in mm."""
    reference, broken = np.asarray(reference) > 0, np.asarray(broken) > 0
    removed, _ = ndimage.label(reference & ~broken)
    ref = reference.copy()
    for f in key.faults:
        if f.kind == "occlusion" and f.center_vox is not None and removed[tuple(f.center_vox)]:
            ref &= removed != removed[tuple(f.center_vox)]
    sp = np.asarray(key.spacing, float)
    half = 0.5 * float(sp.mean())
    sdf = np.where(ref, ndimage.distance_transform_edt(ref, sampling=sp) - half,
                   -(ndimage.distance_transform_edt(~ref, sampling=sp) - half))
    A = np.asarray(affine, float)
    vox = (surf.vertices - A[:3, 3]) @ np.linalg.inv(A[:3, :3]).T
    wall_v = np.unique(surf.faces[surf.face_id == WALL])
    d = ndimage.map_coordinates(sdf, vox.T, order=1, mode="nearest")
    out = {"wall_dist_median_mm": round(float(np.median(np.abs(d[wall_v]))), 2),
           "wall_dist_p95_mm": round(float(np.percentile(np.abs(d[wall_v]), 95)), 2)}
    # d > 0 inside the true vessel; report the opposite so that < 0 = the surface lies inside the true wall
    # (narrower than the vessel), the same sign as the centerline's bridged radius error.
    bv = np.unique(surf.faces[surf.bridged & (surf.face_id == WALL)])
    out["bridged_wall_signed_mm"] = round(float(-np.median(d[bv])), 2) if len(bv) else None
    # A narrowing inside a gap: the wall over its narrowest half, against the narrowed true wall
    # (> 0 = wider than the real lumen there: the narrowing was filled in).
    for f in key.faults:
        n = f.details.get("narrowing")
        if not n:
            continue
        rel = (vox[wall_v] - np.asarray(f.center_vox, float)) * sp
        u = np.asarray(n["direction"], float)
        along = rel @ u
        perp = np.linalg.norm(rel - along[:, None] * u, axis=1)
        sel = (np.abs(along) <= n["length_mm"] / 4) & (perp <= 2 * f.details["vessel_radius_mm"] + 1.0)
        out["narrowing_wall_signed_mm"] = round(float(-np.median(d[wall_v][sel])), 2) if sel.any() else None
        break
    return out


def _summary(rows, name):
    built = [r for r in rows if r["status"] in ("pass", "partial", "refuse")]
    print(f"\n{name}: CFD surfaces for {len(rows)} cases ({len(rows) - len(built)} skipped: centerline refused)")
    for st in ("pass", "partial", "refuse"):
        print(f"  {st:8} {sum(r['status'] == st for r in rows)}")
    if not built:
        return
    num = lambda k: [float(r[k]) for r in built if r.get(k) not in (None, "")]  # noqa: E731
    closed = sum(str(r.get("closed")) == "True" for r in built)
    print(f"  closed {closed}/{len(built)}; volume vs mask median {np.median(num('vol_vs_mask')):.3f} "
          f"({min(num('vol_vs_mask')):.3f}-{max(num('vol_vs_mask')):.3f}); cap width vs centerline "
          f"{np.median(num('cap_vs_centerline_d')):.2f}; flattest-worst cap {max(num('cap_flat_mm')):.4f} mm")
    if num("wall_dist_median_mm"):
        print(f"  wall vs reference: median {np.median(num('wall_dist_median_mm')):.2f} mm, 95th pct "
              f"{np.median(num('wall_dist_p95_mm')):.2f} mm (case medians)")
    b = num("bridged_wall_signed_mm")
    if b:
        print(f"  bridged wall vs the true wall: {np.median(b):+.2f} mm (n={len(b)}; < 0 = narrower than the vessel)")
    n = num("narrowing_wall_signed_mm")
    if n:
        print(f"  wall at a narrowing vs its true wall: {np.median(n):+.2f} mm (n={len(n)}; > 0 = narrowing filled in)")
    for r in built:
        if r["status"] == "refuse":
            print(f"    {r['case_id']} {r.get('variant', '')}: {r['reasons']}")
