"""Flow impact of each repair, from the centerline trees a run already has (no repair or tree is redone).

    python examples/public_demo/flow_impact.py <bench> <run> <repaired dir> [<repaired dir> ...]

For every repaired case with a stored tree (<repaired dir>/centerlines/<case>.json): the pressure drop a
CFD model would see through each repaired gap, against the true vessel there, and through any blockage
that was filled. Writes <repaired dir>/centerlines/flow_impact.csv and prints a summary per folder.
Make the trees first with `conductor centerlines <bench> <run> --repaired <dir>`.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from conductor.benchmark.case import AnswerKey, true_reference
from conductor.benchmark.centerline_score import reference_tree, score_tree
from conductor.core.centerline_tree import CenterlineTree
from conductor.io import load_nifti
from conductor.workflow.centerlines import _flow_summary


def main(bench: Path, run: str, folders: list[str]) -> None:
    keys = bench / "keys"
    manifest = {r["case_id"]: r for r in csv.DictReader(open(keys / "manifest.csv"))}
    refs: dict[str, tuple] = {}  # reference trees, shared by every folder
    for name in folders:
        out = bench / "runs" / run / name / "centerlines"
        rows = []
        for cid in sorted(manifest):
            path = out / f"{cid}.json"
            if not path.exists():
                continue
            tree = CenterlineTree.from_dict(json.loads(path.read_text())["tree"])
            key = AnswerKey.from_json((keys / f"{cid}.json").read_text())
            if cid not in refs:
                reference = true_reference(
                    load_nifti(keys / "references" / f"{manifest[cid]['subject']}.nii.gz").data, key)
                broken = load_nifti(bench / "cases" / cid / "mask.nii.gz").data > 0
                refs[cid] = (key, *reference_tree(reference, broken, key))
            key, ref, occluded, removed = refs[cid]
            s = score_tree(tree, ref, key, occluded, removed)
            for f in s["faults"]:
                if "dp_model_mmHg" in f:
                    rows.append({"case_id": cid, "variant": manifest[cid]["variant"], **f})
        if not rows:
            print(f"{name}: no stored trees with a repaired gap or filled blockage")
            continue
        with open(out / "flow_impact.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["case_id", "variant", "fault", "result", "dp_model_mmHg",
                                               "dp_true_mmHg"])
            w.writeheader()
            w.writerows(rows)
        print(f"\n{name}:")
        flow = {}
        for r in rows:
            flow.setdefault(r["case_id"], []).append(f"{r['fault']}: {r['dp_model_mmHg']} / {r['dp_true_mmHg']}")
        _flow_summary([{"flow": "; ".join(v)} for v in flow.values()])


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
