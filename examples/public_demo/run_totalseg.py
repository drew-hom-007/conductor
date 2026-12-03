"""Run TotalSegmentator on every distinct CT in one or more benchmark sets, to give each case an anatomy map.

Usage (with the TotalSegmentator environment, not the main one):
    .venv-ts/bin/python examples/public_demo/run_totalseg.py <anatomy dir> <benchmark dir> [...] [--device gpu]

--device: mps (Apple silicon, the default), gpu (CUDA) or cpu. TOTALSEG_HOME_DIR, if set, points at
existing model weights (default: <anatomy dir>/../totalseg_home).

Each case gets anatomy from its own CT: cases that share an unchanged scan share one run; a case whose
CT was changed (an occlusion darkens it) gets its own. Two tasks are run:
    total                   117 structures (aorta, trunk, subclavians, CCAs, brachiocephalic veins, bones...)
    headneck_bones_vessels  internal carotids and internal jugular veins (the bright vein next to the carotid)

Output per CT: <anatomy dir>/<name>/total.nii.gz, headneck.nii.gz, labels.json, and each case folder gets an
`anatomy` link to it. Runs that already finished are skipped, so the script can be restarted.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from totalsegmentator.map_to_binary import class_map

TASKS = {"total": "total", "headneck": "headneck_bones_vessels"}


def ct_name(ct: Path) -> str:
    """Original scans keep their scan name; changed CTs are named by content hash."""
    real = ct.resolve()
    if (real.parent / "segmentations").is_dir():  # an untouched scan from the dataset
        return real.parent.name
    return "ct_" + hashlib.md5(real.read_bytes()).hexdigest()[:12]


def run(ct: Path, out: Path, device: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for short, task in TASKS.items():
        target = out / f"{short}.nii.gz"
        if target.exists():
            continue
        cmd = [str(Path(sys.executable).parent / "TotalSegmentator"), "-i", str(ct), "-o", str(target),
               "--ml", "-ta", task, "-d", device, "-q"]
        t = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 and device != "cpu" and "out of memory" in result.stderr:
            # A shared GPU can be full: run this task on the CPU instead of giving up.
            print(f"    {task}: GPU out of memory, retrying on the CPU", flush=True)
            cmd[cmd.index("-d") + 1] = "cpu"
            result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"{task} failed on {ct}:\n{result.stderr[-2000:]}")
        print(f"    {task}: {time.time() - t:.0f} s", flush=True)
    labels = {short: {str(k): v for k, v in class_map[task].items()} for short, task in TASKS.items()}
    (out / "labels.json").write_text(json.dumps(labels, indent=1))


def main(anatomy_dir: Path, benches: list[Path], device: str = "mps") -> None:
    os.environ.setdefault("TOTALSEG_HOME_DIR", str(anatomy_dir.parent / "totalseg_home"))
    jobs: dict[str, tuple[Path, list[Path]]] = {}
    for bench in benches:
        for case in sorted(p for p in (bench / "cases").iterdir() if p.is_dir()):
            ct = case / "ct.nii.gz"
            name = ct_name(ct)
            jobs.setdefault(name, (ct, []))[1].append(case)
    print(f"{len(jobs)} distinct CTs for {sum(len(c) for _, c in jobs.values())} cases", flush=True)

    for i, (name, (ct, cases)) in enumerate(sorted(jobs.items()), 1):
        out = anatomy_dir / name
        print(f"[{i}/{len(jobs)}] {name} ({len(cases)} cases)", flush=True)
        run(ct, out, device)
        for case in cases:
            link = case / "anatomy"
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(os.path.relpath(out, case), link)
    print("done", flush=True)


if __name__ == "__main__":
    device = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "mps"
    paths = [a for a in sys.argv[1:] if not a.startswith("--") and a != device]
    if len(paths) < 2:
        sys.exit(__doc__)
    main(Path(paths[0]).resolve(), [Path(p).resolve() for p in paths[1:]], device)
