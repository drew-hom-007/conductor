"""Anatomy context from label maps (e.g. TotalSegmentator): which structures are at or near a region.

QC uses it to answer questions a CT number alone can't:
- Is this bright stray piece really vessel, or part of a vein or bone? (veins and arteries have the same HU)
- Is a vessel the anatomy model sees missing from the mask? (a missing branch)
- Does the anatomy model see vessel inside a break? (then it is a gap the model missed)

An AnatomyMap holds one or more integer label maps ("tasks"), each with its own id -> name table.
Nothing here depends on TotalSegmentator itself; it only reads its output files.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

VEIN_WORDS = ("vein", "vena_cava", "jugular")
BONE_WORDS = ("vertebra", "rib_", "clavicula", "sternum", "scapula", "humerus", "skull", "hip_", "femur",
              "sacrum", "mandible", "hyoid")
ARTERY_WORDS = ("aorta", "artery", "brachiocephalic_trunk")


def category(name: str) -> str:
    """artery | vein | bone | other, from the structure's name."""
    if any(w in name for w in VEIN_WORDS):
        return "vein"
    if any(w in name for w in ARTERY_WORDS):
        return "artery"
    if any(w in name for w in BONE_WORDS):
        return "bone"
    return "other"


@dataclass
class AnatomyMap:
    maps: dict[str, np.ndarray]  # task -> integer label map (same shape as the CT)
    names: dict[str, dict[int, str]]  # task -> {label id: structure name}

    @classmethod
    def load(cls, folder: str | Path, loader=None) -> AnatomyMap:
        """Read <folder>/labels.json and one <task>.nii.gz per task listed in it."""
        if loader is None:
            from conductor.io import load_nifti as loader
        folder = Path(folder)
        labels = json.loads((folder / "labels.json").read_text())
        maps, names = {}, {}
        for task, table in labels.items():
            path = folder / f"{task}.nii.gz"
            if path.exists():
                maps[task] = np.asarray(loader(path).data).astype(np.int16)
                names[task] = {int(k): v for k, v in table.items()}
        return cls(maps, names)

    def structure(self, name: str) -> np.ndarray | None:
        """Mask of one structure (None if no task has it or it is empty)."""
        for task, table in self.names.items():
            for i, n in table.items():
                if n == name:
                    m = self.maps[task] == i
                    return m if m.any() else None
        return None

    def mask_of(self, kind: str) -> np.ndarray:
        """All structures of one category (artery / vein / bone) combined."""
        shape = next(iter(self.maps.values())).shape
        out = np.zeros(shape, bool)
        for task, table in self.names.items():
            ids = [i for i, n in table.items() if category(n) == kind]
            if ids:
                out |= np.isin(self.maps[task], ids)
        return out

    def describe(self, region: np.ndarray, spacing, near_mm: float = 3.0) -> dict:
        """Which structures a region lies in (share of its voxels) and which are within `near_mm`.

        Returns {"inside": {name: share}, "nearby": [names], "share_by_kind": {artery/vein/bone/other/none: share}}.
        """
        region = np.asarray(region) > 0
        n = int(region.sum())
        if n == 0:
            return {"inside": {}, "nearby": [], "share_by_kind": {}}
        sp = np.asarray(spacing, float)
        box = _box_around(region, sp, near_mm)
        sub = region[box]
        near = ndimage.distance_transform_edt(~sub, sampling=sp) <= near_mm

        inside: dict[str, float] = {}
        kinds = {"artery": 0, "vein": 0, "bone": 0, "other": 0}
        labelled = np.zeros(sub.shape, bool)
        nearby = set()
        for task, labels in self.maps.items():
            lab = labels[box]
            ids, counts = np.unique(lab[sub], return_counts=True)
            for i, c in zip(ids, counts):
                if i == 0:
                    continue
                name = self.names[task].get(int(i), f"{task}_{i}")
                inside[name] = round(c / n, 3)
                kinds[category(name)] += c
            labelled |= sub & (lab > 0)
            for i in np.unique(lab[near & ~sub]):
                if i:
                    nearby.add(self.names[task].get(int(i), f"{task}_{i}"))
        share = {k: round(v / n, 3) for k, v in kinds.items() if v}
        share["none"] = round(1 - labelled.sum() / n, 3)
        return {"inside": dict(sorted(inside.items(), key=lambda kv: -kv[1])),
                "nearby": sorted(nearby - set(inside)), "share_by_kind": share}


def _box_around(region, sp, mm):
    found = ndimage.find_objects(region.astype(np.uint8))[0]
    pad = np.ceil(mm / sp).astype(int) + 1
    return tuple(slice(max(s.start - p, 0), min(s.stop + p, n)) for s, p, n in zip(found, pad, region.shape))
