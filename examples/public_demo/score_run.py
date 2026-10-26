"""Score a QC run against the answer keys.

Usage:
    python examples/public_demo/score_run.py <benchmark dir> <run name>

Prints the summary and writes <benchmark dir>/runs/<run name>/scores.csv and summary.json.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from conductor.benchmark.case import AnswerKey
from conductor.benchmark.score import score_case, summarize
from conductor.core.qc import QCReport


def main(bench: Path, run: str) -> None:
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
    print(f"\nfalse alarms: {summary['false_alarms']}   dangerous bridges: {summary['dangerous_bridges']}")
    print(f"broken cases flagged: {summary['broken_cases_flagged']}   "
          f"controls with any finding: {summary['controls_with_any_finding']}")
    pieces_flag = sum(r["n_pieces"] > 1 for r in rows if r["variant"] != "control")
    print(f"(baseline 'more than one piece' flags {pieces_flag}/{sum(r['variant'] != 'control' for r in rows)} "
          f"broken cases, with no location or diagnosis)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2])
