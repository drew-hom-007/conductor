"""Side check for labelled vessel masks: is the right carotid really on the right, and the left on the left?

Models trained with left-right mirroring can mix up sides, for a whole vessel or for part of one
(e.g. the upper half of the right carotid labelled left). This check needs a label map with one label
per side, and the scan's affine (voxel -> scanner mm, RAS: +x is the patient's left).

Two findings, both kind "side_swap":
- the whole sides are swapped: the "right" label lies to the patient's left of the "left" label;
- a piece is on the wrong side: a separate piece of one side's label lies beyond the midline (the
  midpoint between the two sides) by more than `margin_mm`.

It does not run in the pipeline yet: the pipeline works on one-class masks so far.
"""

from __future__ import annotations

import numpy as np

from conductor.core.connectivity import label_pieces
from conductor.core.qc import Finding


def check_sides(labels, spacing, affine, right=(2,), left=(3,), margin_mm=5.0, min_mm3=20.0) -> list[Finding]:
    labels = np.asarray(labels)
    affine = np.asarray(affine, float)
    vox_mm3 = float(np.prod(spacing))
    side = {"right": np.isin(labels, right), "left": np.isin(labels, left)}
    if not side["right"].any() or not side["left"].any():
        return []
    x = {k: _world_x(np.argwhere(m), affine) for k, m in side.items()}
    rx, lx = float(np.median(x["right"])), float(np.median(x["left"]))
    if rx > lx:  # RAS: the left side has the larger x
        loc = tuple(int(v) for v in np.round(np.argwhere(side["right"]).mean(axis=0)))
        return [Finding("side_swap", loc, None, "swap the right and left labels",
                        {"right_median_x_mm": round(rx, 1), "left_median_x_mm": round(lx, 1), "whole": True})]
    midline = (rx + lx) / 2
    findings = []
    for name, m in side.items():
        pieces, n = label_pieces(m)
        if n < 2:
            continue
        sizes = np.bincount(pieces.ravel())[1:]
        main = int(np.argmax(sizes)) + 1
        for i in range(1, n + 1):
            if i == main or sizes[i - 1] * vox_mm3 < min_mm3:
                continue
            pts = np.argwhere(pieces == i)
            px = float(np.median(_world_x(pts, affine)))
            offset = (midline - px) if name == "left" else (px - midline)  # > 0: on the other side
            if offset > margin_mm:
                other = "left" if name == "right" else "right"
                findings.append(Finding(
                    "side_swap", tuple(int(v) for v in np.round(pts.mean(axis=0))), None,
                    f"relabel this piece as {other}",
                    {"label_side": name, "piece_mm3": round(float(sizes[i - 1] * vox_mm3), 1),
                     "beyond_midline_mm": round(offset, 1), "whole": False}))
    return findings


def _world_x(pts, affine) -> np.ndarray:
    return pts @ affine[0, :3] + affine[0, 3]
