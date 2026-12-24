"""Centerline trees for every repaired case of a run, scored against the clean reference.

    <bench>/runs/<run>/<repaired dir>/centerlines/<case>.json, <case>.vtp, centerline_scores.csv

Uses the stored repaired masks and QC reports: no repair is redone. The gate of the centerline stage
(pass / partial / refuse, with reasons) is recorded per case.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from conductor.audit import AuditLog
from conductor.benchmark.case import AnswerKey, true_reference
from conductor.benchmark.centerline_score import reference_tree, score_tree
from conductor.core.centerline_tree import write_vtp
from conductor.core.qc import QCReport
from conductor.io import load_nifti
from conductor.pipeline import CenterlineStage, Context
from conductor.profile import load_profile
from conductor.workflow import case_folders, load_case


def run_centerlines(bench: Path, run: str, repaired: str = "repaired") -> None:
    bench = Path(bench)
    run_dir = bench / "runs" / run
    config = json.loads((run_dir / "config.json").read_text())
    profile = load_profile(config.get("profile", {}).get("name", "carotid_cca"))
    src = run_dir / repaired
    out = src / "centerlines"
    out.mkdir(exist_ok=True)
    keys = bench / "keys"
    manifest = ({r["case_id"]: r for r in csv.DictReader(open(keys / "manifest.csv"))}
                if (keys / "manifest.csv").exists() else {})
    refs: dict[str, tuple] = {}
    rows = []
    for folder in case_folders(bench):
        cid = folder.name
        if not (src / f"{cid}.nii.gz").exists():
            continue
        case = load_case(folder, config["anatomy"])
        report = QCReport.from_dict(json.loads((run_dir / f"{cid}.json").read_text()))
        mask = load_nifti(src / f"{cid}.nii.gz").data > 0
        ctx = Context(case=case, profile=profile, audit=AuditLog(None, cid), qc_report=report, mask=mask)
        r = CenterlineStage().run(ctx)
        (out / f"{cid}.json").write_text(json.dumps({"status": r.status, "reasons": r.reasons,
                                                     "warnings": r.warnings, "outputs": r.outputs,
                                                     "tree": ctx.tree.to_dict()}, default=str))
        write_vtp(ctx.tree, out / f"{cid}.vtp")
        row = {"case_id": cid, "variant": manifest.get(cid, {}).get("variant", ""), "status": r.status,
               "reasons": "; ".join(r.reasons)}
        if cid in manifest and (keys / f"{cid}.json").exists():
            key = AnswerKey.from_json((keys / f"{cid}.json").read_text())
            subject = manifest[cid]["subject"]
            reference = true_reference(load_nifti(keys / "references" / f"{subject}.nii.gz").data, key)
            ref, occluded, removed = reference_tree(reference, case.mask > 0, key)
            s = score_tree(ctx.tree, ref, key, occluded, removed)
            row.update({k: s[k] for k in ("recall", "precision", "radius_error_mm", "bridged_radius_error_mm",
                                          "bridged_mm", "pieces")},
                       faults="; ".join(f"{x['fault']}: {x['result']}" for x in s["faults"]),
                       flow="; ".join(f"{x['fault']}: {x['dp_model_mmHg']} / {x['dp_true_mmHg']}"
                                      for x in s["faults"] if "dp_model_mmHg" in x))
        rows.append(row)
        print(f"{cid}: {r.status}" + (f" ({'; '.join(r.reasons)})" if r.reasons else ""), flush=True)
    if not rows:
        print(f"no repaired cases in {src}")
        return
    with open(out / "centerline_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    _summary(rows, src.name)


def _summary(rows, name):
    print(f"\n{name}: centerline trees for {len(rows)} cases")
    for st in ("pass", "partial", "refuse"):
        print(f"  {st:8} {sum(r['status'] == st for r in rows)}")
    scored = [r for r in rows if "recall" in r]
    if not scored:
        return
    for v in sorted({r["variant"] for r in scored}):
        rs = [r for r in scored if r["variant"] == v]
        rad = [r["radius_error_mm"] for r in rs if r["radius_error_mm"] is not None]
        brad = [r["bridged_radius_error_mm"] for r in rs if r.get("bridged_radius_error_mm") is not None]
        print(f"  {v:22} recall {np.mean([r['recall'] for r in rs]):.3f}  precision "
              f"{np.mean([r['precision'] for r in rs]):.3f}  radius error {np.median(rad) if rad else float('nan'):.2f} mm"
              + (f"  bridged radius {np.median(brad):+.2f} mm (n={len(brad)})" if brad else ""))
    results: dict[str, dict] = {}
    for r in scored:
        for item in filter(None, r["faults"].split("; ")):
            kind, res = item.split(": ", 1)
            if kind in ("missing_branch", "truncated_branch"):
                res = "back (>= 50%)" if res != "None" and float(res) >= 0.5 else "not back"
            results.setdefault(kind, {}).setdefault(res, 0)
            results[kind][res] += 1
    for kind, counts in results.items():
        print(f"  {kind:22} " + "   ".join(f"{k}: {n}" for k, n in sorted(counts.items())))
    _flow_summary(scored)


def _flow_summary(scored):
    """Pressure drop through each repaired gap (model vs true vessel) and through filled occlusions."""
    gaps, occl = [], []
    for r in scored:
        for item in filter(None, r.get("flow", "").split("; ")):
            kind, vals = item.split(": ", 1)
            model, true = (None if v == "None" else float(v) for v in vals.split(" / "))
            if kind == "gap" and model is not None and true is not None:
                gaps.append(model - true)
            elif kind == "occlusion" and model is not None:
                occl.append(model)
    if gaps:
        e = np.abs(gaps)
        print(f"  flow, bridged gaps (n={len(gaps)}): pressure drop error median {np.median(e):.2f} mmHg, "
              f"max {e.max():.2f}; model higher than truth (too narrow) in {sum(g > 0.5 for g in gaps)}, "
              f"lower (too wide) in {sum(g < -0.5 for g in gaps)} (by > 0.5 mmHg)")
    print(f"  flow, filled occlusions: {len(occl)}" + (
        f" (the model sends flow down a blocked vessel; pressure drop there {np.median(occl):.2f} mmHg)"
        if occl else ""))
