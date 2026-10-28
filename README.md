# conductor

**Find, explain, repair and learn from vessel segmentation failures in CT.**

Segmentation models (nnU-Net, TotalSegmentator) can score a high Dice and still break a vessel into pieces.
A broken vessel can't be measured or simulated. `conductor` is a fixed workflow plus one AI agent that steps in
when quality control fails: it diagnoses the break, proposes a repair, checks the repair, and queues it for a
human to approve.

> Status: early work in progress. Done: core metrics (step 1), the broken-vessel benchmark (step 2),
> a rule-based QC check scored against it (step 3), and the repair tools with an anatomy map (step 4,
> tools first; the AI agent that calls them comes next).

## What's here so far

| Module | What it measures | Why |
|---|---|---|
| `conductor.core.connectivity` | How many separate pieces a mask has (6- or 26-connectivity) | A vessel tree should be one piece; extra pieces mean breaks or stray blobs |
| `conductor.core.cldice` | Dice and clDice (centerline Dice) | Dice barely notices a small gap; neither does clDice. Piece counts do |
| `conductor.core.skeleton` | Centerline map: tips, branch points, segments | Needed to place faults (and later, repairs) in sensible spots |
| `conductor.benchmark` | Breaks a clean mask on purpose (gap, occlusion, missing branch, stray piece, side swap) and writes an answer key | The test set the agent is scored on |
| `conductor.core.qc` | Finds what is wrong with a mask without the answer: stray blobs, breaks (gap vs possible occlusion, from the CT), a missing paired branch | The deterministic baseline the agent has to beat |
| `conductor.core.anatomy` | Reads TotalSegmentator label maps; says what a region lies in (artery, vein, bone) | Tells a stray in a vein from a cut-off piece of artery; shows where a missing artery should be |
| `conductor.core.repair` | Bridges gaps, deletes strays, adds missing arteries, never fills an occlusion, then re-runs QC | The repair half of detect → diagnose → repair → verify |
| `conductor.benchmark.score` | Matches findings to answer keys: found / misdiagnosed / missed, false alarms, dangerous calls; repair quality | How every method is compared |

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

3. `examples/public_demo/run_totalseg.py` (optional, in a separate environment with TotalSegmentator)
   runs the `total` and `headneck_bones_vessels` tasks once per distinct CT and links the label maps
   into each case as `anatomy/` (~4–5 min per CT on an Apple-silicon laptop; 39 CTs).
4. `examples/public_demo/run_qc.py <bench> <run> [--anatomy]` runs QC on `cases/` only (it never opens
   the keys); `run_repair.py <bench> <run>` repairs every case from those findings and re-checks it;
   `score_run.py <bench> <run>` scores the findings and, if repairs exist, the repairs.

### Results: rule-based QC with an anatomy map (v4)

Rules were developed on the seed-0 set and then run **once**, frozen, on a second set built with seed 1
(same 13 scans, new faults). Both sets: 52 cases each (39 broken, 13 controls). "Anatomy" = the
same QC given a TotalSegmentator anatomy map of each CT (`--anatomy`); "CT only" = without it.

| | CT only, seed 0 | CT only, seed 1 | **anatomy, seed 0** (development) | **anatomy, seed 1** (check) |
|---|---|---|---|---|
| Occlusions found (called occlusion) | 13/13 | 12/13 | 13/13 | 13/13 |
| Gaps found (called gap) | 25/26 | 24/26 | 26/26 | 25/26 |
| Stray pieces found | 11/13 | 11/13 | 13/13 | 12/13 |
| Missing CCA found | 10/13 | 10/13 | 13/13 | 13/13 |
| Mean location error, breaks (gaps, occlusions) | 1.5–2.0 mm | 1.4–1.9 mm | 1.5–1.6 mm | 1.6–1.9 mm |
| Controls with any finding | **0/13** | **0/13** | **0/13** | **0/13** |
| False alarms | 0 | 2 | 0 | 0 |
| Dangerous calls (occlusion or stray called a gap) | 0 | 2 | 0 | 1 |
| Broken cases flagged | 36/39 | 36/39 | 39/39 | 39/39 |
| Baseline "more than one piece" (no location or diagnosis) | 26/39 | 26/39 | 26/39 | 26/39 |

What the anatomy map adds:
- **Strays in bright tissue.** A blob inside a vein or bone is a stray however bright it is; a piece
  inside an artery is a cut-off fragment.
- **Missing arteries.** An expected artery (here both CCAs) with an uncovered stretch of at least 20 mm
  is missing, at that spot. A stretch that sits between two pieces of the mask is a break instead.
- **Curved gaps.** The CT is sampled on the artery voxels inside the gap, not on a straight line.
- **The right partner across a break.** A jump whose straight path leaves the artery costs more, so a
  cut-off carotid is not joined to the subclavian next to it.

The occlusion decision is still made by the CT (dark in the gap = possible occlusion), never by the
anatomy model, which may draw an artery straight through a real blockage.

Errors on the check set (seed 1):
- **A stray in the thyroid gland was called a gap and bridged** (the dangerous call). The thyroid is bright
  on contrast CT, and the rule only counted veins and bone as "not this artery". Fix for the next
  version: any labelled non-artery structure counts. It must be checked on a fresh set, not on seed 1.
- **A gap was called an occlusion** (the safe direction: not bridged, sent to a person). The CT in that
  gap is dark (48 HU vs 239 HU next to it).

### Repairs (step 4, tools only, no AI yet)

`run_repair.py` applies each finding: delete strays, bridge gaps (a tube between the two tips, as wide
as the narrower end), add a missing artery from the anatomy map, and **never fill a possible occlusion**
("needs a clinician"). It then re-runs QC on the result. Scored against the clean mask, with the occluded
stretch left out of the target (a correct repair leaves it open):

| | CT only, seed 0 | CT only, seed 1 | **anatomy, seed 0** | **anatomy, seed 1** |
|---|---|---|---|---|
| clDice before → after: gap + stray | 0.996 → 0.999 | 0.996 → 0.999 | 0.996 → 1.000 | 0.996 → 1.000 |
| clDice before → after: missing CCA | 0.959 → 0.959 | 0.958 → 0.958 | 0.959 → 0.999 | 0.958 → 0.999 |
| clDice before → after: occlusion + gap | 0.997 → 1.000 | 0.998 → 1.000 | 0.997 → 1.000 | 0.998 → 1.000 |
| Right number of pieces after repair | 49/52 | 50/52 | 52/52 | 51/52 |
| Added outside the true vessel (all cases) | 34 mm³ | 27 mm³ | 158 mm³ | 219 mm³ |
| Cases with > 50 mm³ added outside | 0 | 0 | 0 | 2 |
| Occlusions filled | 0 | 0 | 0 | 0 |

The two seed-1 cases over 50 mm³: the bridged thyroid stray (74 mm³), and a CCA added back from the
anatomy map that is drawn wider than the dataset's own label (111 mm³). More volume lands outside with the
anatomy map because it repairs more: CT-only QC can't add a missing CCA back at all, and leaves the strays
it mistook for fragments in place.

**Caveat:** the 13 scans are part of TotalSegmentator's own training data, so its anatomy maps are more
accurate here than they would be on new scans. The CCAs come from the `total` task; the
`headneck_bones_vessels` task adds the jugular veins, ICAs and neck cartilages, and finds almost nothing
on a chest-centred scan.

History: v1 placed breaks by the closest surfaces, so a fragment next to another vessel was "joined" to
that neighbour, the same way a bright-path bridge can join a carotid to a subclavian. v2 joins pieces
tip to tip, preferring tips that face each other, and compares brightness with the vessel right next to
the break. v3 finds the neck's midline from the airway (the body often fills the whole image width).
v4 adds the anatomy map and ignores vessel ends where the scan's field of view cuts a vessel off (the
"CT only" columns are v4 without the map; v3 scored 24/26 gaps and 1 false alarm on seed 0).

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
