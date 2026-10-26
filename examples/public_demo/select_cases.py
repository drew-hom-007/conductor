"""Pick TotalSegmentator-dataset scans that can serve as clean arch/carotid references.

Usage:
    python examples/public_demo/select_cases.py <dataset dir> <output csv>

<dataset dir> is the unzipped TotalSegmentator dataset (s0000/ct.nii.gz, s0000/segmentations/*.nii.gz,
meta.csv). A scan is usable when:
  - both common carotid arteries are labelled (the scan covers the neck),
  - each CCA is at least MIN_CCA_MM long head-to-foot (room to place faults),
  - the median CT value inside the CCAs is at least MIN_HU (contrast-filled, so an "occlusion" can
    be simulated by darkening it),
  - the arch tree (aorta + brachiocephalic trunk + subclavians + CCAs) is one 6-connected piece
    (a clean reference must not already be broken).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from conductor.core import count_pieces
from conductor.io import load_nifti

MIN_HU = 200.0
MIN_CCA_MM = 40.0
TREE = [
    "aorta",
    "brachiocephalic_trunk",
    "subclavian_artery_right",
    "subclavian_artery_left",
    "common_carotid_artery_right",
    "common_carotid_artery_left",
]
CCAS = ["common_carotid_artery_right", "common_carotid_artery_left"]


def read_meta(root: Path) -> dict[str, dict]:
    path = root / "meta.csv"
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8-sig")  # the file starts with a byte-order mark
    dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=";,")
    return {row["image_id"]: row for row in csv.DictReader(text.splitlines(), dialect=dialect)}


def head_foot_axis(affine: np.ndarray) -> int:
    """Array axis that points most nearly head-to-foot (scanner z)."""
    return int(np.argmax(np.abs(affine[2, :3])))


def extent_mm(mask: np.ndarray, axis: int, spacing) -> float:
    idx = np.nonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))[0]
    return float((idx[-1] - idx[0] + 1) * spacing[axis]) if len(idx) else 0.0


def check_subject(subject: Path) -> dict:
    seg = subject / "segmentations"
    row: dict = {"subject": subject.name}
    ccas = {}
    for name in CCAS:
        vol = load_nifti(seg / f"{name}.nii.gz")
        ccas[name] = vol.data > 0
    row["spacing"] = "x".join(f"{s:.2f}" for s in vol.spacing)
    axis = head_foot_axis(vol.affine)
    row["cca_r_mm"] = round(extent_mm(ccas[CCAS[0]], axis, vol.spacing), 1)
    row["cca_l_mm"] = round(extent_mm(ccas[CCAS[1]], axis, vol.spacing), 1)

    if not all(m.any() for m in ccas.values()):
        return {**row, "usable": False, "reason": "neck not covered (a CCA label is empty)"}
    if min(row["cca_r_mm"], row["cca_l_mm"]) < MIN_CCA_MM:
        return {**row, "usable": False, "reason": f"CCA shorter than {MIN_CCA_MM:.0f} mm"}

    ct = load_nifti(subject / "ct.nii.gz").data
    both = ccas[CCAS[0]] | ccas[CCAS[1]]
    row["cca_median_hu"] = round(float(np.median(ct[both])), 1)

    tree = both.copy()
    for name in TREE:
        if name not in CCAS:
            tree |= load_nifti(seg / f"{name}.nii.gz").data > 0
    row["tree_pieces"] = count_pieces(tree)

    if row["cca_median_hu"] < MIN_HU:
        return {**row, "usable": False, "reason": f"no contrast (median {row['cca_median_hu']} HU)"}
    if row["tree_pieces"] != 1:
        return {**row, "usable": False, "reason": f"arch tree already in {row['tree_pieces']} pieces"}
    return {**row, "usable": True, "reason": ""}


def main(root: Path, out_csv: Path) -> None:
    meta = read_meta(root)
    subjects = sorted(p for p in root.iterdir() if (p / "ct.nii.gz").exists())
    rows = []
    for i, subject in enumerate(subjects, 1):
        try:
            row = check_subject(subject)
        except Exception as e:  # a broken file should not stop the whole scan
            row = {"subject": subject.name, "usable": False, "reason": f"error: {e}"}
        row["study_type"] = meta.get(subject.name, {}).get("study_type", "")
        rows.append(row)
        print(f"[{i}/{len(subjects)}] {subject.name}: {'USABLE' if row['usable'] else row['reason']}", flush=True)

    fields = ["subject", "usable", "reason", "study_type", "spacing", "cca_r_mm", "cca_l_mm",
              "cca_median_hu", "tree_pieces"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n = sum(r["usable"] for r in rows)
    print(f"\n{n} of {len(rows)} scans usable -> {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
