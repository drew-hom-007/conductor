"""Repair every case of a benchmark set with the simple baselines (no CT, no QC findings), for comparison.

Usage:
    python examples/public_demo/run_baselines.py <bench> <run> [baseline ...]

Writes <bench>/runs/<run>/repaired_baseline_<name>/<case>.nii.gz and <case>.json, the same layout as
conductor's own repair folders, so `conductor score <bench> <run>` scores them the same way. The
baselines never send a case to a person or a clinician. Baselines: see conductor.benchmark.baselines.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from conductor.benchmark.baselines import BASELINES, run_baseline
from conductor.io import load_nifti, save_nifti


def main(bench: Path, run: str, names: list[str]) -> None:
    cases = sorted(p for p in (bench / "cases").iterdir() if p.is_dir())
    for name in names:
        out = bench / "runs" / run / f"repaired_baseline_{name}"
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for case in cases:
            vol = load_nifti(case / "mask.nii.gz")
            repaired = run_baseline(name, vol.data > 0, vol.spacing)
            save_nifti(repaired.astype("uint8"), vol.affine, out / f"{case.name}.nii.gz")
            (out / f"{case.name}.json").write_text(json.dumps(
                {"case_id": case.name, "route": f"baseline_{name}",
                 "actions": [{"done": f"baseline {name} (no CT, no findings)"}]}, indent=2))
        print(f"{name}: {len(cases)} cases in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    if len(args) < 2:
        sys.exit(__doc__)
    main(Path(args[0]), args[1], args[2:] or list(BASELINES))
