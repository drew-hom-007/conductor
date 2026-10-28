"""Run QC on every benchmark case. Reads only cases/ (never the answer keys).

Usage:
    python examples/public_demo/run_qc.py <benchmark dir> <run name> [--anatomy]

Writes <benchmark dir>/runs/<run name>/<case>.json (one QC report per case) and config.json.
Missing-branch check: with --anatomy, the case's TotalSegmentator map (cases/<case>/anatomy, made by
run_totalseg.py) must contain both common carotids in the mask; without it, the pairing rule (both
sides of the neck should reach about the same height) is used.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from conductor.core.anatomy import AnatomyMap
from conductor.core.qc import check_mask
from conductor.io import load_nifti

EXPECTED_ARTERIES = ["common_carotid_artery_right", "common_carotid_artery_left"]


def main(bench: Path, run: str, use_anatomy: bool) -> None:
    out = bench / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    config = {"anatomy": use_anatomy, "expected_arteries": EXPECTED_ARTERIES if use_anatomy else [],
              "paired_top_branches": True}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    cases = sorted(p for p in (bench / "cases").iterdir() if p.is_dir())
    t0 = time.time()
    for case in cases:
        mask = load_nifti(case / "mask.nii.gz")
        ct = load_nifti(case / "ct.nii.gz")
        anatomy = AnatomyMap.load(case / "anatomy") if use_anatomy else None
        report = check_mask(mask.data, mask.spacing, image=ct.data, affine=mask.affine,
                            anatomy=anatomy, expected_arteries=config["expected_arteries"],
                            paired_top_branches=True)
        (out / f"{case.name}.json").write_text(json.dumps(report.to_dict(), indent=2))
        kinds = ", ".join(f.kind for f in report.findings) or "no findings"
        print(f"{case.name}: {report.n_pieces} piece(s); {kinds}", flush=True)
    print(f"\n{len(cases)} cases checked in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    main(Path(args[0]), args[1], "--anatomy" in sys.argv)
