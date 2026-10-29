"""Repair every case from a QC run's findings, then re-check it. Reads only cases/ and the QC run.

Usage:
    python examples/public_demo/run_repair.py <benchmark dir> <qc run name> [--sure-only]

Writes <benchmark dir>/runs/<run>/repaired/<case>.nii.gz and <case>.json (what was done, and QC
on the result). Score it with score_run.py, which then also reports repair quality.
With --sure-only, findings with doubts are not repaired but queued for review, and the output goes
to repaired_sure_only/ instead (score it with score_run.py <bench> <run> --sure-only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from conductor.core.anatomy import AnatomyMap
from conductor.core.qc import QCReport
from conductor.core.repair import repair_and_verify
from conductor.io import load_nifti, save_nifti


def main(bench: Path, run: str, sure_only: bool = False) -> None:
    run_dir = bench / "runs" / run
    config = json.loads((run_dir / "config.json").read_text())
    out = run_dir / ("repaired_sure_only" if sure_only else "repaired")
    out.mkdir(exist_ok=True)
    for case in sorted(p for p in (bench / "cases").iterdir() if p.is_dir()):
        report = QCReport.from_dict(json.loads((run_dir / f"{case.name}.json").read_text()))
        mask = load_nifti(case / "mask.nii.gz")
        ct = load_nifti(case / "ct.nii.gz")
        anatomy = AnatomyMap.load(case / "anatomy") if config["anatomy"] else None
        repaired, log = repair_and_verify(mask.data, mask.spacing, report.findings, image=ct.data,
                                          affine=mask.affine, anatomy=anatomy, sure_only=sure_only,
                                          expected_arteries=config["expected_arteries"],
                                          paired_top_branches=config["paired_top_branches"])
        save_nifti(repaired, mask.affine, out / f"{case.name}.nii.gz")
        (out / f"{case.name}.json").write_text(json.dumps(
            {"actions": log.actions, "after": log.after.to_dict()}, indent=2, default=str))
        done = "; ".join(a["done"] for a in log.actions) or "nothing to do"
        left = ", ".join(f.kind for f in log.after.findings) or "clean"
        print(f"{case.name}: {done} -> after: {left}", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    main(Path(args[0]), args[1], "--sure-only" in sys.argv)
