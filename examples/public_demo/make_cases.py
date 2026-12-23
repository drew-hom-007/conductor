"""Generate the broken-carotid benchmark from TotalSegmentator-dataset scans.

Usage:
    python examples/public_demo/make_cases.py <dataset dir> <selection csv> <out dir> [seed] [--hard | --v2 | --narrow]

For every usable scan in the selection CSV (from select_cases.py), the clean arch tree (aorta, trunk,
subclavians, CCAs) is broken in four ways, with faults only on the common carotids:

    gap+stray        a gap (3-9 mm) and a stray blob
    occlusion+gap    an occlusion (5-12 mm, CT darkened) and a gap
    missing          one whole CCA removed
    control          no faults (to measure false alarms)

With --hard, the variants are the cases the rules find hard to call:

    long_gap+near_stray    a long gap (12-20 mm: a straight bridge may cut a corner) and a stray
                           blob only 1.5-3 mm from the vessel wall
    faint_occlusion+gap    an occlusion darkened to only 30-60% of the vessel's brightness (close to
                           the gap/occlusion cutoff) and a gap
    double_gap             two gaps 12-20 mm apart, leaving a short loose piece of vessel between them
    control                no faults

With --v2, the variants copy failures seen in real model outputs:

    origin_gap             a gap (4-10 mm) right where a CCA leaves the trunk or arch (0-4 mm from it),
                           next to the vessel it should be joined to (and the neighbour it shouldn't)
    truncated_short        a CCA cut short at its top end by 8-18 mm (under QC's 20 mm missing-stretch rule)
    truncated_long         a CCA cut short by 22-35 mm
    control                no faults

With --narrow, gaps over a real narrowing (a stenosis the CT still shows as bright):

    narrowed_gap           a gap (8-12 mm) whose middle 3-5 mm is narrowed to 40-50% of the vessel's radius
                           in both the label and the CT (an hourglass), so the truth there is narrow
    plain_gap              a gap of the same length with no narrowing (the repair must still fill it fully)
    control                no faults

Output (the agent only ever sees cases/; keys/ is the answer sheet):

    out/cases/case_001/ct.nii.gz     CT (a link to the original unless an occlusion changed it)
    out/cases/case_001/mask.nii.gz   broken vessel mask
    out/keys/case_001.json           answer key
    out/keys/manifest.csv            case -> scan, variant, faults
    out/keys/references/<scan>.nii.gz  clean tree, for scoring repairs

Case numbers are shuffled, so the number doesn't give away the scan or the variant.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

from conductor.benchmark import make_case
from conductor.io import load_nifti, save_nifti
from conductor.profile import load_profile

PROFILE = load_profile("carotid_cca")  # the arch tree and where the faults go (conductor/profiles/)
TREE = PROFILE.tree
TARGET = PROFILE.fault_targets


def plan_for(variant: str, rng: np.random.Generator) -> list[dict]:
    def mm(lo, hi):  # random length, rounded to 0.5 mm
        return float(np.round(rng.uniform(lo, hi) * 2) / 2)

    if variant == "gap+stray":
        return [{"kind": "gap", "length_mm": mm(3, 9)}, {"kind": "stray_piece", "radius_mm": mm(2, 4)}]
    if variant == "occlusion+gap":
        return [{"kind": "occlusion", "length_mm": mm(5, 12)}, {"kind": "gap", "length_mm": mm(3, 9)}]
    if variant == "missing":
        return [{"kind": "missing_branch", "min_length_mm": 30.0}]
    if variant == "control":
        return []
    if variant == "long_gap+near_stray":
        return [{"kind": "gap", "length_mm": mm(12, 20)},
                {"kind": "stray_piece", "radius_mm": mm(2, 4), "distance_mm": (1.5, 3.0)}]
    if variant == "faint_occlusion+gap":
        return [{"kind": "occlusion", "length_mm": mm(5, 12), "dim_fraction": round(float(rng.uniform(0.3, 0.6)), 2)},
                {"kind": "gap", "length_mm": mm(3, 9)}]
    if variant == "origin_gap":
        return [{"kind": "gap", "length_mm": mm(4, 10), "at_origin_mm": (0.0, 4.0)}]
    if variant == "truncated_short":
        return [{"kind": "truncated_branch", "length_mm": mm(8, 18)}]
    if variant == "truncated_long":
        return [{"kind": "truncated_branch", "length_mm": mm(22, 35)}]
    if variant == "narrowed_gap":
        return [{"kind": "narrowed_gap", "length_mm": mm(8, 12), "narrow_mm": mm(3, 5),
                 "narrow_fraction": round(float(rng.uniform(0.4, 0.5)), 2)}]
    if variant == "plain_gap":
        return [{"kind": "gap", "length_mm": mm(8, 12)}]
    if variant == "double_gap":
        return [{"kind": "gap", "length_mm": mm(3, 6)},
                {"kind": "gap", "length_mm": mm(3, 6), "near_previous_mm": (12.0, 20.0)}]
    raise ValueError(variant)


VARIANTS = ["gap+stray", "occlusion+gap", "missing", "control"]
HARD_VARIANTS = ["long_gap+near_stray", "faint_occlusion+gap", "double_gap", "control"]
V2_VARIANTS = ["origin_gap", "truncated_short", "truncated_long", "control"]
NARROW_VARIANTS = ["narrowed_gap", "plain_gap", "control"]


def load_tree(subject: Path):
    """Label map of the arch tree (1..6 in TREE order), plus spacing and affine."""
    labels = None
    for i, name in enumerate(TREE, 1):
        vol = load_nifti(subject / "segmentations" / f"{name}.nii.gz")
        if labels is None:
            labels = np.zeros(vol.data.shape, np.uint8)
        labels[(vol.data > 0) & (labels == 0)] = i
    return labels, vol.spacing, vol.affine


def structure_at(labels: np.ndarray, voxel) -> str:
    i = int(labels[tuple(voxel)])
    return TREE[i - 1] if i else "outside the tree"


def main(root: Path, selection: Path, out: Path, seed: int = 0, hard: bool = False, v2: bool = False,
         narrow: bool = False) -> None:
    subjects = [r["subject"] for r in csv.DictReader(open(selection)) if r["usable"] == "True"]
    variants = NARROW_VARIANTS if narrow else V2_VARIANTS if v2 else HARD_VARIANTS if hard else VARIANTS
    jobs = [(s, v) for s in subjects for v in variants]
    numbers = np.random.default_rng(seed).permutation(len(jobs)) + 1  # shuffled case numbers
    (out / "cases").mkdir(parents=True, exist_ok=True)
    (out / "keys" / "references").mkdir(parents=True, exist_ok=True)

    manifest = []
    cache: dict[str, tuple] = {}
    for (subject, variant), n in zip(jobs, numbers):  # scan by scan, so each CT loads once
        n = int(n)
        case_id = f"case_{n:03d}"
        if subject not in cache:
            labels, spacing, affine = load_tree(root / subject)
            ct = load_nifti(root / subject / "ct.nii.gz")
            save_nifti(labels > 0, affine, out / "keys" / "references" / f"{subject}.nii.gz")
            cache = {subject: (labels, spacing, affine, ct)}  # keep one scan in memory
        labels, spacing, affine, ct = cache[subject]
        target = np.isin(labels, [TREE.index(t) + 1 for t in TARGET])
        case_rng = np.random.default_rng([seed, n])
        plan = plan_for(variant, case_rng)

        row = {"case_id": case_id, "subject": subject, "variant": variant}
        try:
            broken, new_ct, key = make_case(labels > 0, spacing, plan, seed=int(case_rng.integers(1 << 31)),
                                            case_id=case_id, image=ct.data, target=target)
        except ValueError as e:
            manifest.append({**row, "faults": "", "status": f"failed: {e}"})
            print(f"{case_id} {subject} {variant}: FAILED ({e})", flush=True)
            continue
        for f in key.faults:
            f.details["structure"] = structure_at(labels, f.center_vox)

        case_dir = out / "cases" / case_id
        case_dir.mkdir(exist_ok=True)
        save_nifti(broken, affine, case_dir / "mask.nii.gz")
        ct_path = case_dir / "ct.nii.gz"
        if ct_path.is_symlink() or ct_path.exists():
            ct_path.unlink()
        if any(f.kind == "occlusion" or "narrowing" in f.details for f in key.faults):  # CT changed
            save_nifti(np.round(new_ct).astype(np.int16), affine, ct_path)
        else:
            os.symlink(os.path.relpath(root / subject / "ct.nii.gz", case_dir), ct_path)
        (out / "keys" / f"{case_id}.json").write_text(key.to_json())

        faults = "; ".join(f"{f.kind} {f.size_mm:g}mm @ {f.details['structure']}" for f in key.faults)
        manifest.append({**row, "faults": faults, "status": "ok"})
        print(f"{case_id} {subject} {variant}: {faults or 'no faults'}", flush=True)

    manifest.sort(key=lambda m: m["case_id"])
    with open(out / "keys" / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "subject", "variant", "faults", "status"])
        w.writeheader()
        w.writerows(manifest)
    ok = sum(m["status"] == "ok" for m in manifest)
    print(f"\n{ok} of {len(manifest)} cases written -> {out}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) not in (3, 4):
        sys.exit(__doc__)
    main(Path(args[0]), Path(args[1]), Path(args[2]), int(args[3]) if len(args) == 4 else 0, "--hard" in sys.argv,
         "--v2" in sys.argv, "--narrow" in sys.argv)
