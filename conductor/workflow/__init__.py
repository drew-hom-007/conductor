"""Batch runs over a benchmark (or any folder of cases), built on conductor.pipeline.

A case folder holds mask.nii.gz, ct.nii.gz and (optionally) anatomy/ with labels.json and one label map
per task. The batch functions only read cases/ and their own run folders, never the answer keys
(except score_run, whose job that is).
"""

from __future__ import annotations

from pathlib import Path

from conductor.core.anatomy import AnatomyMap
from conductor.io import load_nifti
from conductor.pipeline import Case


def load_case(folder: str | Path, use_anatomy: bool = False) -> Case:
    folder = Path(folder)
    mask = load_nifti(folder / "mask.nii.gz")
    ct = load_nifti(folder / "ct.nii.gz") if (folder / "ct.nii.gz").exists() else None
    anatomy = AnatomyMap.load(folder / "anatomy") if use_anatomy else None
    return Case(folder.name, mask.data, mask.spacing, affine=mask.affine,
                ct=None if ct is None else ct.data, anatomy=anatomy)


def case_folders(bench: str | Path) -> list[Path]:
    return sorted(p for p in (Path(bench) / "cases").iterdir() if p.is_dir())
