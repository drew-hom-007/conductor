"""Score a QC run (and its repair folders) against the benchmark's answer keys.

Writes <bench>/runs/<run>/scores.csv and summary.json, and repair_scores.csv in each repaired*/ folder.
Incomplete repair folders (an interrupted run) are scored on the cases that are there, and say so.
"""

from __future__ import annotations


import csv
import json
from pathlib import Path

import numpy as np

from conductor.benchmark.case import AnswerKey, true_reference
from conductor.benchmark.score import OUTCOMES, repair_metrics, repair_outcome, score_case, summarize
from conductor.benchmark.stats import fmt_count, fmt_mean
from conductor.core.qc import QCReport
from conductor.io import load_nifti


def score_run(bench: Path, run: str) -> None:
    """Score a QC run and every repair folder in it; writes scores.csv, summary.json, repair_scores.csv."""
    run_dir = bench / "runs" / run
    manifest = {r["case_id"]: r for r in csv.DictReader(open(bench / "keys" / "manifest.csv"))}
    scores, rows = [], []
    for case_id in sorted(manifest):
        key = AnswerKey.from_json((bench / "keys" / f"{case_id}.json").read_text())
        report = QCReport.from_dict(json.loads((run_dir / f"{case_id}.json").read_text()))
        s = score_case(key, report.findings)
        scores.append(s)
        rows.append({
            "case_id": case_id,
            "variant": manifest[case_id]["variant"],
            "n_pieces": report.n_pieces,
            "outcomes": "; ".join(f"{o['fault']}: {o['outcome']}"
                                  + (f" as {o['finding']}" if o["outcome"] == "misdiagnosed" else "")
                                  for o in s.outcomes),
            "false_alarms": "; ".join(fa["finding"] for fa in s.false_alarms),
        })

    with open(run_dir / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(scores)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"{'fault':16} {'n':>3} {'found':>6} {'misdiag':>8} {'missed':>7} {'loc err mm':>11}")
    for kind, k in summary["by_kind"].items():
        print(f"{kind:16} {k['n']:3d} {k['found']:6d} {k['misdiagnosed']:8d} {k['missed']:7d} "
              f"{str(k['mean_location_error_mm']):>11}")
    print(f"\nfalse alarms: {summary['false_alarms']}   dangerous bridges: {summary['dangerous_bridges']}   "
          f"dangerous deletions: {summary['dangerous_deletions']}")
    print(f"broken cases flagged: {summary['broken_cases_flagged']}   "
          f"controls with any finding: {summary['controls_with_any_finding']}")
    pieces_flag = sum(r["n_pieces"] > 1 for r in rows if r["variant"] != "control")
    print(f"(baseline 'more than one piece' flags {pieces_flag}/{sum(r['variant'] != 'control' for r in rows)} "
          f"broken cases, with no location or diagnosis)")

    for repaired_dir in sorted(p for p in run_dir.glob("repaired*") if p.is_dir()):  # all repair modes
        score_repairs(bench, repaired_dir, manifest)


def score_repairs(bench: Path, repaired_dir: Path, manifest: dict) -> None:
    """Repair quality per case and in total (written to <repaired dir>/repair_scores.csv)."""
    rows = []
    missing = [c for c in sorted(manifest)
               if not ((repaired_dir / f"{c}.nii.gz").exists() and (repaired_dir / f"{c}.json").exists())]
    if len(missing) == len(manifest):
        print(f"\n{repaired_dir.name}: no repaired cases, skipped")
        return
    for case_id in sorted(manifest):
        if case_id in missing:  # an interrupted run: score what is there, and say what isn't
            continue
        key = AnswerKey.from_json((bench / "keys" / f"{case_id}.json").read_text())
        reference = true_reference(load_nifti(bench / "keys" / "references" / f"{manifest[case_id]['subject']}.nii.gz").data, key)
        broken = load_nifti(bench / "cases" / case_id / "mask.nii.gz").data
        repaired = load_nifti(repaired_dir / f"{case_id}.nii.gz").data
        actions = json.loads((repaired_dir / f"{case_id}.json").read_text())["actions"]
        m = repair_metrics(repaired, broken, reference, key)
        to_person = any("queued" in a["done"] and "occlusion" not in a["done"] for a in actions)
        to_clinician = any("occlusion" in a["done"] for a in actions)
        has_occlusion = any(f.kind == "occlusion" for f in key.faults)
        rows.append({"case_id": case_id, "variant": manifest[case_id]["variant"], **m,
                     "queued_for_review": to_person, "sent_to_clinician": to_clinician,
                     "outcome": repair_outcome(m, has_occlusion, to_person, to_clinician)})
    with open(repaired_dir / "repair_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{repaired_dir.name}:  {'variant':20} {'n':>3} {'clDice before':>14} {'after':>6} "
          f"{'right pieces':>13} {'to person':>10} {'to clinician':>13}")
    for variant in sorted({r["variant"] for r in rows}):
        rs = [r for r in rows if r["variant"] == variant]
        right_pieces = sum(r["pieces_after"] == r["pieces_target"] for r in rs)
        print(f"{'':{len(repaired_dir.name) + 3}}{variant:20} {len(rs):3d} "
              f"{np.mean([r['cldice_before'] for r in rs]):14.3f} {np.mean([r['cldice_after'] for r in rs]):6.3f} "
              f"{right_pieces:>10d}/{len(rs)} {sum(r['queued_for_review'] for r in rs):>10d} "
              f"{sum(r['sent_to_clinician'] for r in rs):>13d}")
    print(f"wrong additions: {sum(r['wrong_additions_mm3'] for r in rows):.0f} mm3 in "
          f"{sum(r['wrong_additions_mm3'] > 50 for r in rows)} cases (> 50 mm3)   "
          f"occlusions filled: {sum(r['filled_occlusion_mm3'] > 0 for r in rows)}   "
          f"cases to a person (unsure): {sum(r['queued_for_review'] for r in rows)}   "
          f"to a clinician (possible occlusion): {sum(r['sent_to_clinician'] for r in rows)}")
    counts = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
    print("outcomes: " + "   ".join(f"{o}: {n}" for o, n in counts.items() if n or o == "right"))
    n = len(rows)
    print(f"right: {fmt_count(counts['right'], n)}   occlusions filled: "
          f"{fmt_count(sum(r['filled_occlusion_mm3'] > 0 for r in rows), n)}")
    print(f"ccDice {fmt_mean([r['ccdice_before'] for r in rows])} -> {fmt_mean([r['ccdice_after'] for r in rows])}   "
          f"Betti-0 error {fmt_mean([abs(r['betti0_before'] - r['betti0_target']) for r in rows], 2)} -> "
          f"{fmt_mean([abs(r['betti0_after'] - r['betti0_target']) for r in rows], 2)}")
    if missing:
        print(f"INCOMPLETE: {len(rows)} of {len(manifest)} cases scored; missing {', '.join(missing)}")
