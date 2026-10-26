# conductor

**Find, explain, repair and learn from vessel segmentation failures in CT.**

Segmentation models (nnU-Net, TotalSegmentator) can score a high Dice and still break a vessel into pieces.
A broken vessel can't be measured or simulated. `conductor` is a fixed workflow plus one AI agent that steps in
when quality control fails: it diagnoses the break, proposes a repair, checks the repair, and queues it for a
human to approve.

> Status: early work in progress. Done: core metrics (step 1) and the broken-vessel benchmark generator (step 2).

## What's here so far

| Module | What it measures | Why |
|---|---|---|
| `conductor.core.connectivity` | How many separate pieces a mask has (6- or 26-connectivity) | A vessel tree should be one piece; extra pieces mean breaks or stray blobs |
| `conductor.core.cldice` | Dice and clDice (centerline Dice) | Dice barely notices a small gap; neither does clDice. Piece counts do |
| `conductor.core.skeleton` | Centerline map: tips, branch points, segments | Needed to place faults (and later, repairs) in sensible spots |
| `conductor.benchmark` | Breaks a clean mask on purpose (gap, occlusion, missing branch, stray piece, side swap) and writes an answer key | The test set the agent is scored on |

### Benchmark faults

| Fault | What it does | A good agent should |
|---|---|---|
| gap | removes a short piece of vessel; the CT still shows contrast | bridge it |
| occlusion | removes a piece and darkens the CT there (a really blocked artery) | flag it, **not** bridge it |
| missing_branch | removes a whole terminal branch | add it back |
| stray_piece | adds a small separate blob near the vessel | delete it |
| side_swap | swaps two labels (right/left) | swap them back |

```python
from conductor.benchmark import make_case
plan = [{"kind": "gap", "length_mm": 3}, {"kind": "missing_branch"}, {"kind": "stray_piece"}]
broken, image, key = make_case(mask, spacing, plan, seed=4, image=ct, case_id="case_001",
                               target=carotids)  # optional: only break these vessels
print(key.to_json())  # what was broken, where, and what should be done about it
```

### Public benchmark (TotalSegmentator dataset)

Built from the [TotalSegmentator dataset](https://zenodo.org/records/10047292) small subset
(CC BY 4.0; Wasserthal et al., Radiology: AI 2023). Data is downloaded, never committed.

1. `examples/public_demo/select_cases.py`: keeps scans where both common carotids are labelled, at least
   40 mm long, contrast-filled (median ≥ 200 HU) and the arch tree (aorta, trunk, subclavians, CCAs) is
   one piece. Small subset: **13 of 102** scans pass.
2. `examples/public_demo/make_cases.py`: four versions per scan, faults only on the CCAs:
   gap + stray piece, occlusion + gap, one missing CCA, and an untouched control (to count false alarms).
   **52 cases**. Case numbers are shuffled; answer keys live apart from the cases so an agent can't see them.

Limitations: the dataset is resampled to 1.5 mm voxels (a CCA is ~4–5 voxels wide), and it has no
internal/external carotid labels, so bifurcation faults aren't covered yet.

## Install (development)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## Data policy

This repo uses **public data only**. No patient images, labels, IDs or dates are ever committed;
a git hook (`.githooks/pre-commit`) blocks commits that look like they contain them.
Enable it once per clone:

```bash
git config core.hooksPath .githooks
```

## References

- Shit et al., *clDice: a novel topology-preserving loss function for tubular structure segmentation*, CVPR 2021.
- Isensee et al., *nnU-Net*, Nature Methods 2021.
- Wasserthal et al., *TotalSegmentator*, Radiology: AI 2023.

## License

Apache-2.0
