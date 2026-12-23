"""Build one benchmark case: apply a list of faults to a clean mask and keep the answer key."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from conductor.benchmark.faults import (Fault, add_gap, add_narrowed_gap, add_occlusion, add_stray_piece,
                                        remove_branch, truncate_branch)


@dataclass
class AnswerKey:
    case_id: str
    seed: int
    spacing: tuple[float, float, float]
    faults: list[Fault]

    def to_json(self) -> str:
        return json.dumps(
            {"case_id": self.case_id, "seed": self.seed, "spacing": list(self.spacing),
             "faults": [asdict(f) for f in self.faults]},
            indent=2,
        )

    @classmethod
    def from_json(cls, text: str) -> AnswerKey:
        d = json.loads(text)
        faults = []
        for f in d["faults"]:
            center = tuple(f["center_vox"]) if f["center_vox"] is not None else None
            faults.append(Fault(**{**f, "center_vox": center}))
        return cls(d["case_id"], d["seed"], tuple(d["spacing"]), faults)


def make_case(mask, spacing, plan, seed, case_id="case_000", image=None, target=None,
              min_separation_mm=15.0, margin_mm=25.0):
    """Break a clean mask according to `plan` and return (broken mask, image, AnswerKey).

    plan is a list of fault settings, applied in order, e.g.
        [{"kind": "gap", "length_mm": 5}, {"kind": "stray_piece"}, {"kind": "occlusion", "length_mm": 8}]
    Faults are kept at least `min_separation_mm` apart so each one can be scored on its own.
    `target` (optional, same shape as mask) limits where faults go, e.g. only the carotids.
    The same mask, plan and seed always give the same case.

    The image is only changed by occlusions and narrowed gaps. Work happens inside the mask's bounding box plus
    `margin_mm` (much faster on a full CT); fault positions in the key are full-volume voxel indices.
    """
    rng = np.random.default_rng(seed)
    full = np.asarray(mask) > 0
    img = None if image is None else np.array(image, copy=True)

    box, lo = _crop_box(full, spacing, margin_mm)
    sub = full[box]
    sub_img = None if img is None else img[box]
    if target is not None:
        target = np.asarray(target) > 0
        if target.shape != full.shape:
            raise ValueError(f"target shape {target.shape} does not match mask shape {full.shape}")
    sub_target = None if target is None else target[box]

    faults: list[Fault] = []
    for step in plan:
        params = {k: v for k, v in step.items() if k != "kind"}
        common = {"rng": rng, "min_separation_mm": min_separation_mm, "target": sub_target,
                  "avoid": [f.center_vox for f in faults]}
        kind = step["kind"]
        if kind == "gap":
            sub, f = add_gap(sub, spacing, **params, **common)
        elif kind == "occlusion":
            if sub_img is None:
                raise ValueError("an occlusion needs the CT image")
            sub, sub_img, f = add_occlusion(sub, sub_img, spacing, **params, **common)
        elif kind == "narrowed_gap":
            if sub_img is None:
                raise ValueError("a narrowed gap needs the CT image")
            sub, sub_img, f = add_narrowed_gap(sub, sub_img, spacing, **params, **common)
        elif kind == "missing_branch":
            sub, f = remove_branch(sub, spacing, **params, **common)
        elif kind == "truncated_branch":
            sub, f = truncate_branch(sub, spacing, **params, **common)
        elif kind == "stray_piece":
            sub, f = add_stray_piece(sub, spacing, **params, **common)
        else:
            raise ValueError(f"unknown fault kind {kind!r} (for side_swap, call swap_sides on a label map)")
        faults.append(f)

    out = full.copy()
    out[box] = sub
    if img is not None:
        img[box] = sub_img
    for f in faults:  # crop coordinates -> full-volume coordinates
        f.center_vox = tuple(int(c + o) for c, o in zip(f.center_vox, lo))
        if "ends_vox" in f.details:
            f.details["ends_vox"] = [[int(c + o) for c, o in zip(e, lo)] for e in f.details["ends_vox"]]
        for k in ("tip_vox", "new_end_vox"):
            if k in f.details:
                f.details[k] = [int(c + o) for c, o in zip(f.details[k], lo)]
        if "narrowing" in f.details:
            n = f.details["narrowing"]
            n["narrowed_vox"] = [[int(c + o) for c, o in zip(v, lo)] for v in n["narrowed_vox"]]
    key = AnswerKey(case_id, int(seed), tuple(float(s) for s in spacing), faults)
    return out, img, key


def true_reference(reference, key: AnswerKey) -> np.ndarray:
    """The clean reference as the vessel really is in this case: minus the lumen any narrowing fault
    took away (the label and CT were narrowed there, so a full-width repair is wrong)."""
    ref = np.asarray(reference) > 0
    for f in key.faults:
        vox = f.details.get("narrowing", {}).get("narrowed_vox")
        if vox:
            ref = ref.copy()
            ref[tuple(np.asarray(vox).T)] = False
    return ref


def _crop_box(mask, spacing, margin_mm):
    found = ndimage.find_objects(mask.astype(np.uint8))
    if not found:
        raise ValueError("mask is empty")
    pad = np.ceil(margin_mm / np.asarray(spacing, float)).astype(int)
    lo = np.array([max(s.start - p, 0) for s, p in zip(found[0], pad)])
    hi = [min(s.stop + p, n) for s, p, n in zip(found[0], pad, mask.shape)]
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)), lo
