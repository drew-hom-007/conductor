"""Run QC on every benchmark case. Reads only cases/ (never the answer keys).

Usage:
    python examples/public_demo/run_qc.py <benchmark dir> <run name>

Writes <benchmark dir>/runs/<run name>/<case>.json (one QC report per case).
Anatomy rule for the arch/carotid benchmark: the common carotids are a pair, so both sides of the
neck should reach about the same height.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from conductor.core.qc import check_mask
from conductor.io import load_nifti

def main(bench: Path, run: str) -> None:
    out = bench / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p for p in (bench / "cases").iterdir() if p.is_dir())
    t0 = time.time()
    for case in cases:
        mask = load_nifti(case / "mask.nii.gz")
        ct = load_nifti(case / "ct.nii.gz")
        report = check_mask(mask.data, mask.spacing, image=ct.data, affine=mask.affine,
                            paired_top_branches=True)
        (out / f"{case.name}.json").write_text(json.dumps(report.to_dict(), indent=2))
        kinds = ", ".join(f.kind for f in report.findings) or "no findings"
        print(f"{case.name}: {report.n_pieces} piece(s); {kinds}", flush=True)
    print(f"\n{len(cases)} cases checked in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2])
