# conductor

**Find, explain, repair and learn from vessel segmentation failures in CT.**

Segmentation models (nnU-Net, TotalSegmentator) can score a high Dice and still break a vessel into pieces.
A broken vessel can't be measured or simulated. `conductor` is a fixed workflow plus one AI agent that steps in
when quality control fails: it diagnoses the break, proposes a repair, checks the repair, and queues it for a
human to approve.

> Status: early work in progress. Done: core metrics (step 1), the broken-vessel benchmark (step 2),
> and a rule-based QC check scored against it (step 3).

## What's here so far

| Module | What it measures | Why |
|---|---|---|
| `conductor.core.connectivity` | How many separate pieces a mask has (6- or 26-connectivity) | A vessel tree should be one piece; extra pieces mean breaks or stray blobs |
| `conductor.core.cldice` | Dice and clDice (centerline Dice) | Dice barely notices a small gap; neither does clDice. Piece counts do |
| `conductor.core.skeleton` | Centerline map: tips, branch points, segments | Needed to place faults (and later, repairs) in sensible spots |
| `conductor.benchmark` | Breaks a clean mask on purpose (gap, occlusion, missing branch, stray piece, side swap) and writes an answer key | The test set the agent is scored on |
| `conductor.core.qc` | Finds what is wrong with a mask without the answer: stray blobs, breaks (gap vs possible occlusion, from the CT), a missing paired branch | The deterministic baseline the agent has to beat |
| `conductor.benchmark.score` | Matches findings to answer keys: found / misdiagnosed / missed, false alarms, dangerous calls | How every method is compared |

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

3. `examples/public_demo/run_qc.py` runs QC on `cases/` only (it never opens the keys);
   `examples/public_demo/score_run.py` then scores the saved findings.

### Results: rule-based QC (v3)

QC was developed on the seed-0 set and checked on a second set built with seed 1 (same 13 scans,
new faults). Both sets: 52 cases each (39 broken, 13 controls).

| | seed 0 (development) | seed 1 (check) |
|---|---|---|
| Occlusions found (called occlusion) | 13/13 | 12/13 |
| Gaps found (called gap) | 24/26 | 24/26 |
| Stray pieces found | 11/13 | 11/13 |
| Missing CCA found | 10/13 | 10/13 |
| Mean location error, breaks | 1.5–1.9 mm | 1.4–1.9 mm |
| Controls with any finding | **0/13** | **0/13** |
| False alarms | 1 | 2 |
| Dangerous calls (occlusion or stray called a gap) | 0 | 2 |
| Broken cases flagged | 36/39 | 36/39 |
| Baseline "more than one piece" (no location or diagnosis) | 26/39 | 26/39 |

What the rules can't do yet (the agent's job):
- **Strays in bright tissue.** A blob that lands in a vein or bone looks like vessel to a HU rule; both
  dangerous calls are this. Checking it against an anatomy model (is this inside a vein?) should fix it.
- **Missing CCA on 3 scans.** The other vessels on that side still reach about as high, so the
  left/right height rule doesn't fire.
- **Curved vessels.** The CT is sampled along a straight tip-to-tip line; when the carotid curves, the
  line runs through tissue and a gap can look like an occlusion.

History: the first version (v1) placed breaks by the closest surfaces. When a cut-off fragment ran next
to another vessel, the "break" pointed into that neighbour, the same way a bright-path bridge can join a
carotid to a subclavian. v2 joins pieces tip to tip, preferring tips that face each other, and
compares brightness with the vessel right next to the break. v3 finds the neck's midline from the
airway (the body often fills the whole image width, so the image centre is not the body's).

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
