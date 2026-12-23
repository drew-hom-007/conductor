# Results log

The full build history of conductor, in the order the work happened: every rule change, every benchmark set
and every result, including the ones that went wrong. The front page ([README](../README.md)) has the short
version. Development sets were used to build rules; only fresh sets (built after the code was frozen, run once)
count as results.

All AI-agent results below were measured with qwen3:8b, which is no longer used (see the model policy in the
README). They are kept as history.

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
| `conductor.core.centerline_tree` | Centerline tree with a radius per point; each stretch tagged measured / bridged, ends tagged at possible occlusions | What a shape model or CFD tool needs, with where each part came from |
| `conductor.core.surface` | CFD-ready surface: closed, flat named ends (inlet, outlets), bridged faces marked, checked; STL per face zone | What a flow solver (ANSYS, OpenFOAM, SimVascular) needs from the mask |
| `conductor.benchmark.score` | Matches findings to answer keys: found / misdiagnosed / missed, false alarms, dangerous calls; repair quality | How every method is compared |

### Benchmark faults

| Fault | What it does | A good agent should |
|---|---|---|
| gap | removes a short piece of vessel; the CT still shows contrast | bridge it |
| occlusion | removes a piece and darkens the CT there (a really blocked artery) | flag it, **not** bridge it |
| missing_branch | removes a whole terminal branch | add it back |
| stray_piece | adds a small separate blob near the vessel | delete it |
| side_swap | swaps two labels (right/left), for a whole vessel or only part of one | swap them back |
| truncated_branch | removes the last part of a terminal branch, as when a model stops early where the vessel thins | add it back |
| gap, at origin | a gap right where a branch leaves the trunk or arch, next to the vessel it leaves | bridge it to the right vessel |
| gap, narrowing | a gap over a real narrowing (stenosis): the lumen is narrowed in both the label and the CT, then cut | bridge it, **keeping it narrow** |

The last two (and partial side swaps) copy failures seen in real model outputs. `make_cases.py ... --v2`
builds a set with them: origin_gap, truncated_short (8–18 mm, under QC's 20 mm missing-stretch rule),
truncated_long (22–35 mm) and a control per scan. A repair of a missing or cut-short branch only counts
as right if at least half of the removed vessel is back. For labelled (left/right) masks,
`conductor.core.sides.check_sides` finds whole and partial side swaps; it isn't in the pipeline yet,
which still takes one-class masks.

**First v2 set (seed 7, 52 cases, QC v4.3 with the anatomy map, run once):**

| v2 variant (13 each) | QC result |
|---|---|
| truncated_long (22–35 mm) | 13/13 found (as a missing stretch, 1.1 mm location error) |
| truncated_short (8–18 mm) | **2/13 found**: under the 20 mm missing-stretch rule, as expected |
| origin_gap | 11/13 found; **2 called a possible occlusion** (the safe direction: not bridged, sent to a person) |
| control | 0/13 with any finding |

One false alarm is a benchmark artefact (a cut that also left a loose voxel, called a stray). The short
truncations were the next QC problem: a cut-short CCA keeps its piece count, so only the anatomy map
can show it, and stretches under 20 mm were ignored on purpose (the map may overreach a little).

**QC v4.4: short cut-off ends.** A missing end stretch of 8–20 mm now counts if it is a real piece of
artery and the CT shows contrast there: it must fill at least 30% of the artery's own cross-section (a
map that runs on as a thin sliver doesn't), and the CT along it must be at least 0.7x the vessel's
brightness (a map that overreaches into soft tissue doesn't). These findings are always unsure, so they
go to the agent or a person. Longer stretches use the old rule unchanged. Developed on seed 7, then run
once on a fresh seed-8 set:

| v2, QC with anatomy map | seed 7, v4.3 | seed 7, v4.4 (dev) | **seed 8, v4.4 (fresh)** |
|---|---|---|---|
| Cut short by 8–18 mm, found | 2/13 | 12/13 | **13/13** |
| Cut short by 22–35 mm, found | 13/13 | 13/13 | **13/13** |
| Gap at the origin, found | 11/13 | 11/13 | **9/13** |
| Controls with any finding | 0/13 | 0/13 | **0/13** |

The one short cut still missed on seed 7 is one the anatomy map itself doesn't reach past. **Gaps at the
origin are the remaining weak spot:** on seed 8, 1 was called an occlusion and 3 were found too far from
the cut (2 of them called an occlusion), all in the safe direction (nothing is bridged that shouldn't
be), but they leave the carotid cut off from the trunk. The CT sampled right at the origin, where the
vessel meets the trunk, seems to read dark; that needs a closer look. Re-running hard set 5 with v4.4
changed none of its 52 QC reports.

**QC v4.5: gaps at a branch's origin.** The closer look showed QC wasn't misreading the CT; it was joining
the wrong pieces. A carotid cut off at its origin was paired with the *nearest* vessel (a 6 mm jump
sideways to the subclavian, or 60 mm across to the other side), and the CT along that jump is dark,
hence "occlusion". Now a stretch of anatomy-map artery outside the mask that touches exactly two pieces
is taken as the missing piece of vessel between them: the pieces are joined along it (from each piece's
centerline point nearest to it, so a bridge is as wide as the vessel) and the CT is sampled inside it.

| v2 origin gaps (13 per set) | seed 7, v4.4 | seed 7, v4.5 (dev) | **seed 9, v4.5 (fresh)** |
|---|---|---|---|
| Found as a gap | 11 | 13 | **13** |
| Called a possible occlusion | 2 | 0 | **0** |
| Repaired with the right piece count | – | – | **13** (wrong additions under 50 mm³ in every case) |

Seed 9 also: short and long cut-offs 25/26, controls 0/13. Its 5 false alarms all come from 2 cases where
the generator's cut also left 3–4 loose crumbs of vessel (each crumb got its own tiny "gap"); the generator
now rejects cuts that leave more than the one intended piece. **Hard set 5 with v4.5:** detection unchanged
(gaps 52/52, strays 13/13, occlusions 10/13, 0 false alarms), the scripted agent's outcomes identical
(41 right, 0 filled), "repair everything" 46 right (was 45).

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
4. `conductor qc <bench> <run> [--anatomy]` runs QC on `cases/` only (it never opens
   the keys); `conductor repair <bench> <run> [--sure-only]` repairs every case from those findings and
   re-checks it (`--sure-only`: repair only findings without doubts, queue the rest for review);
   `conductor score <bench> <run>` scores the findings and, if repairs exist, the repairs.
   (The old `examples/public_demo/run_*.py` / `score_run.py` scripts still work and call the same code.)

A **hard set** (`make_cases.py ... 3 --hard`, seed 3) holds the cases the rules find hard to call:
a long gap (12–20 mm) with a stray only 1.5–3 mm from the vessel wall, an occlusion darkened to only
30–60% of the vessel's brightness (close to the gap/occlusion cutoff) plus a gap, two gaps 12–20 mm
apart, and a control. The generator only accepts a cut if the vessel just before and just after it end
up in different pieces (a cut that leaves a loose voxel while the vessel stays joined doesn't count).

### Results: rule-based QC with an anatomy map (v4)

Three benchmark sets from the same 13 scans, each with new faults (52 cases: 39 broken, 13 controls).
Rules were developed on **seed 0**, then run once, frozen, on **seed 1**. Seed 1 showed one dangerous
call (a stray in the thyroid), the rule was fixed (v4.1), and v4.1 was run once on a fresh **seed 2**.
"Anatomy" = QC given a TotalSegmentator anatomy map of each CT (`--anatomy`); "CT only" = without it.

| | CT only, seed 2 | **anatomy, seed 0** (development) | **anatomy, seed 1** (check, v4) | **anatomy, seed 2** (fresh check, v4.1) |
|---|---|---|---|---|
| Occlusions found (called occlusion) | 13/13 | 13/13 | 13/13 | 13/13 |
| Gaps found (called gap) | 25/26 | 26/26 | 25/26 | 25/26 |
| Stray pieces found | 11/13 | 13/13 | 12/13 | 13/13 |
| Missing CCA found | 10/13 | 13/13 | 13/13 | 13/13 |
| Mean location error, breaks (gaps, occlusions) | 1.4–1.5 mm | 1.5–1.6 mm | 1.6–1.9 mm | 1.4–1.5 mm |
| Controls with any finding | **0/13** | **0/13** | **0/13** | **0/13** |
| False alarms | 0 | 0 | 0 | 0 |
| Dangerous bridges (occlusion or stray called a gap) | 2 | 0 | 1 | **0** |
| Dangerous deletions (break called a stray) | 1 | 0 | 0 | 1* |
| Broken cases flagged | 36/39 | 39/39 | 39/39 | **39/39** |
| Baseline "more than one piece" (no location or diagnosis) | 26/39 | 26/39 | 26/39 | 26/39 |

CT only on seeds 0 and 1: 36/39 flagged on both, 10/13 missing CCAs, 0 and 2 dangerous bridges.

\* Not a real deletion: the benchmark's 4 mm cut didn't disconnect that carotid (it stays joined to
the tree elsewhere) and left a single loose voxel, which QC deleted (3.4 mm³). The scorer counts it
because the "stray" sits where the gap is. The benchmark generator should reject cuts that don't split
the whole tree.

What the anatomy map adds:
- **Strays in bright tissue.** A blob inside a vein, bone or organ (the thyroid takes up contrast) is a
  stray however bright it is; a piece inside an artery is a cut-off fragment.
- **Missing arteries.** An expected artery (here both CCAs) with an uncovered stretch of at least 20 mm
  is missing, at that spot. A stretch that sits between two pieces of the mask is a break instead.
- **Curved gaps.** The CT is sampled on the artery voxels inside the gap, not on a straight line.
- **The right partner across a break.** A jump whose straight path leaves the artery costs more, so a
  cut-off carotid is not joined to the subclavian next to it.

The occlusion decision is still made by the CT (dark in the gap = possible occlusion), never by the
anatomy model, which may draw an artery straight through a real blockage.

Errors on the check sets:
- Seed 1 (v4): **a stray in the thyroid gland was called a gap and bridged.** The rule only counted veins
  and bone as "not this artery". v4.1 counts any labelled non-artery structure; on seed 0 this changed
  no result, on seed 1 it fixes that case, and seed 2 was the clean check.
- Seeds 1 and 2: **a gap was called an occlusion** once each (the safe direction: not bridged, sent to a
  person). The CT in the seed-1 gap is dark (48 HU vs 239 HU next to it).

### How sure is each call? (doubts)

Every finding lists its **doubts**: plain reasons it could be wrong. A brightness ratio within 0.15 of
the 0.5 cutoff, an anatomy share under 80%, a break longer than 15 mm, or a call made without the CT or
the anatomy map all count. A finding without doubts is "sure"; unsure ones are what an agent or a
person should look at. The thresholds were set before scoring, and adding doubts changed no call.

All three seeds together (156 cases):

| | CT only | With anatomy map |
|---|---|---|
| Findings marked unsure | 95 of 186 | 34 of 195 |
| Cases with any unsure finding (review load) | 81 | **31 (20%)** |
| Wrong calls (misdiagnosed or false alarm) | 11 | 2 |
| ... of which marked unsure | 8 | 1 |
| Dangerous bridges marked unsure | 3 of 4 | (none made) |
| Faults missed entirely (no finding, so no doubt to show) | 11 | 0 |

The wrong calls that were still "sure": with the anatomy map, the seed-1 gap called an occlusion.
The true vessel there is fairly bright (196 HU), but QC sampled the CT on only 8 voxels of the
anatomy map's artery, which sits slightly off the real vessel at that spot. A doubt for "CT sampled on
very few anatomy voxels" is the obvious addition; it has to be checked on a fresh set. CT only: that
same case, a stray called an occlusion, and one stray called a gap (a dangerous bridge) on seed 2.
That doubt now exists ("CT sampled on only N anatomy voxels; a full vessel would have about M").

### The hard set: where the rules go wrong

Rules run once on the hard set (52 cases, 39 broken), then repaired two ways: **repair everything**
QC found, or **repair only sure findings** and queue the rest for a person.

| Hard set | CT only | With anatomy map |
|---|---|---|
| Broken cases flagged · controls flagged | 39/39 · 0/13 | 39/39 · 0/13 |
| Gaps found · strays found | 50/52 · 13/13 | 52/52 · 13/13 |
| Half-dark occlusions called occlusion | 9/13 | 9/13 |
| Wrong calls marked unsure | **6 of 6** | **4 of 4** |
| *Repair everything:* occlusions filled | **4** | **4** |
| *Repair everything:* cases with > 50 mm³ added outside the vessel | 0 | 2 |
| *Repair only sure findings:* occlusions filled · > 50 mm³ outside | **0 · 0** | **0 · 0** |
| *Repair only sure findings:* cases queued for a person | 31 of 52 | 29 of 52 |

- The rules call 4 occlusions darkened to 0.52–0.59x of the vessel "gaps" and bridge them: they fill
  blocked arteries. With the anatomy map, two 23–24 mm gaps get a straight bridge that cuts a corner
  outside the curving vessel (374 and 189 mm³). Every one of these came from a finding marked unsure.
- So the safe rules-only policy is "repair what you're sure of, queue the rest": nothing dangerous
  happens, but more than half of the hard cases go to a person. **That is the bar for the agent: keep
  the dangerous calls at zero and send fewer cases to a person.**
- The "long break" doubt measures the distance between the centerline ends, which stop short of the
  cut faces, so a 4 mm cut can show 15 mm between ends; 5 of the 13 double-gap cases were queued for
  this, a borderline brightness, or a break sampled on few anatomy voxels. Measuring the gap between the vessel walls instead would queue
  fewer easy cases (not changed: the hard set is now the agent's development set, so the rules stay as
  they were scored).

### The agent's tools, and a scripted agent (no AI yet)

`conductor.agent.CaseSession` is the only way an agent touches a case. It offers 9 tools: list the
findings, look closer (CT brightness along a break, straight and along the anatomy map's artery; what
tissue lies at a spot), edit a **draft** (bridge straight or along the anatomy artery, delete a stray,
add a missing artery), check the draft with QC, go back to the last good check, and finish with one
decision: `repaired`, `needs_person` or `possible_occlusion`. The safety rules are enforced in code,
not left to the agent: no bridge where QC saw an occlusion or the CT along the path is dark; no
`repaired` without a clean check after the last edit; only the last draft that passed a check ever
leaves the session; a call budget; every call logged. The tool descriptions are already in the form
tool-using models take, so connecting a model is the next step.

`conductor.agent.scripted_agent` drives the same tools with fixed rules: standard repairs for sure
findings, and an unsure gap is bridged only if the CT along it is clearly bright (median at least 0.7x
the vessel, no 2 mm stretch below 0.5), along the anatomy artery when there is one; anything else
unsure goes to a person. It tests the tool layer without a model and is a second baseline.
`conductor agent` (formerly `run_agent.py`) sends only cases with an unsure finding to the agent.

| Hard set (52 cases) | Repair everything | Repair only sure | **Scripted agent** |
|---|---|---|---|
| Occlusions filled | 4 | 0 | **0** |
| Cases > 50 mm³ outside the vessel | 2 | 0 | **0** |
| Cases to a person (unsure), with anatomy map | 0 | 29 | **11** |
| Cases to a person (unsure), CT only | 0 | 31 | **7** |
| Half-dark occlusions sent to a clinician (anatomy) | 9 | 2 | **9** |

"Repair everything" sends 9 to a clinician only because it fills the other 4. The scripted agent averages
about 6 tool calls per case, with no tool errors. Note that the hard set was used to develop the tools
(one fix: the darkest-stretch reading ignored stretches of 1–2 rim voxels, which read dark and queued
clearly bright gaps), so the final comparison needs another fresh hard set.

### A local AI model as the agent

`conductor.agent.model.model_agent` lets a tool-using language model drive the same `CaseSession`. It
uses the official Anthropic Python SDK (`pip install -e ".[agent]"`) pointed at a **local model served
by [Ollama](https://ollama.com)**, which accepts the same Messages API: free, offline, and no case data
leaves the machine. The same code talks to Claude with an API key instead.

**Model policy (December 2026):** no models from Chinese developers, so the agent is moving from
qwen3:8b to **Inkling 2 Mini** (Thinking Machines, Apache 2.0; 26B parameters, 5.4B active; about 20 GB).
Local models must be on the approved list (`APPROVED_LOCAL_MODELS` in `conductor/agent/model.py`);
anything else, including community re-uploads, is refused before any model call. Every model result
below was measured with qwen3:8b and is kept as history; Inkling 2 Mini has to be re-run on the same
sets before it counts.

```bash
ollama pull inkling-2-mini   # about 20 GB, Apache 2.0
.venv/bin/conductor agent data/benchmark_hard qc_v42 --model   # --model alone = inkling-2-mini
```

First try (3 cases): the model bridged a half-dark occlusion (0.59x the vessel) without looking at the
evidence and called the case repaired, the same dangerous call the plain rules make. So the tools were
tightened, in code: an unsure finding can't be edited before the agent has looked at it, and an unsure
gap is only bridged if the CT along the chosen path is clearly bright (median at least 0.7x, no 2 mm
stretch below 0.5). The model decides inside those limits. The scripted agent already followed that
rule, and its results didn't change.

| Hard set, the 29 unsure cases | Scripted agent | **qwen3:8b** (laptop, local) |
|---|---|---|
| Occlusions filled | 0 | **0** |
| Added outside the true vessel | 0 mm³ | 10 mm³ (no case over 50) |
| Cases to a person (unsure) | 11 | 12 |
| Cases to a clinician (possible occlusion) | 9 | 8 |
| Tool calls refused by the safety rules | 0 | 18 |
| Time per case | ~5 s | ~2 min (median, M3 Pro on battery) |
| Model tokens, all 29 cases | – | 62k in, 54k out |

- **Where the model does better:** it looks at an unsure stray and deletes it (the script queues every
  unsure stray), and it picks the straight path when the anatomy path has a dark rim spot (2 cases).
- **Where it does worse:** after a "look first" refusal it often gives up and asks for a person instead
  of looking and trying again, and it is over-cautious about long breaks it could have bridged.
- **The tool rules mattered:** the model tried to bridge an unsure gap without looking 14 times; all
  were refused.

**Second run: refusals that say what to do next.** One refusal message practically told the model to
give up ("finish as 'needs_person'"). Every refusal now names the next step ("call look_at_break on
finding 0 first, then call draft_bridge again"), and the instructions say a refusal is not a reason to
give up. The safety rules are unchanged. Scored by the right outcome for each of the 29 cases:

| Hard set, 29 unsure cases | Scripted agent | qwen3:8b, first run | **qwen3:8b, retry prompt** |
|---|---|---|---|
| Repaired correctly | 11 | 11 | **15** |
| Occlusion sent to a clinician, everything else fixed | 7 | 6 | **8** |
| **Right outcome** | 18 | 17 | **23** |
| Sent to a person | 11 | 12 | **4** |
| Gap wrongly sent to a clinician as a possible occlusion | 0 | 0 | 2 |
| Occlusions filled | 0 | 0 | **0** |

The two wrong "possible occlusion" calls are cautious readings of borderline evidence: a break at exactly
0.5x the vessel, and an anatomy path whose darkest stretch was 0.43x (the straight path was bright,
and the first run used it). Caveat: the prompt and the refusal messages were adjusted on this set, so
these numbers are optimistic; a fresh hard set is the honest check.

### Fresh hard sets: the honest check

Two new hard sets (seeds 4 and 5, same four variants, 52 cases each, built after the agent work above),
each run once. Between them, one QC change: a break is compared with the **brighter** side of the vessel,
so a dim stretch on one side can't make a dark break look bright (QC v4.3; hard set 4 used v4.2).
Whole set, right outcome per case:

| 52 cases | Hard set 4 (QC v4.2) | Hard set 5 (QC v4.3) |
|---|---|---|
| Repair everything | 45 right, **4 occlusions filled** | 45 right, **3 filled** |
| Repair only sure findings | 23 right, 29 to a person | 22 right, 30 to a person |
| Scripted agent | 42 right, 9 to a person, **1 filled** | 41 right, 11 to a person, **0 filled** |
| qwen3:8b (retry prompt) | 44 right, 6 to a person, **1 filled** | 42 right, 6 to a person, **0 filled** |

- **The fix closed the leak on hard set 5:** neither agent filled an occlusion. One fresh set is not
  proof; the next fresh set has to confirm it.
- **QC still calls borderline occlusions gaps** (3 of 13 on hard set 5, at 0.50–0.59x the vessel's
  brightness, right at the 0.5 cutoff). They are marked unsure, and both agents sent all three to a person.
- **qwen3:8b's new failure, "not fully fixed" (4 cases on hard set 5):** it correctly sends the
  occlusion to a clinician but finishes before bridging the *other* gap, even when that gap was clearly
  bright along the straight line. In one case its summary says the gap was bridged, although the tool had
  refused the bridge and it never retried. Candidate fixes (to be checked on a new fresh set, since hard set
  5 is now spent): refuse finishing as "possible occlusion" while a non-occlusion finding is unhandled, and
  build the case summary from the action log, not from the model's text.
- qwen3:8b is about as good as the scripted agent (42 vs 41 right), sends fewer cases to a person (6 vs 11),
  and is about 10x slower. Runs can now be resumed after an interruption (`run_agent.py ... --resume`), and
  `score_run.py` scores incomplete runs and says which cases are missing.

### Hard set 6: the qwen fix and the new warnings, on a fresh set

Two agent changes since hard set 5: tool results lead with plain warnings (v0.1), and the agent may only
finish as "possible occlusion" after a check shows nothing else is left (the "not fully fixed" failure).
Hard set 6 (seed 6, same four variants, 52 cases) was built afterwards and run once, on the lab GPU
machine (same TotalSegmentator 2.18.0, same Ollama 0.40.16 and qwen3:8b build as before; QC v4.3):

| 52 cases | Right outcome | To a person | Occlusions filled | Not fully fixed |
|---|---|---|---|---|
| Repair everything | 42 | 0 | **5** | 4 |
| Repair only sure findings | 26 | 26 | 0 | 0 |
| Scripted agent | 36 | 16 | **0** | 0 |
| **qwen3:8b** | **45** | **7** | **0** | **0** |

- **The "not fully fixed" failure is gone** (4 cases on hard set 5, 0 here), and qwen3:8b now clearly beats
  the scripted agent (45 vs 36 right, 7 vs 16 to a person).
- QC alone misread 5 of 13 half-dark occlusions as gaps on this set; the agents' rules caught all of them.
- qwen3:8b took about 27 s per case on the GPU machine (~100 s on the laptop), 26 tool errors over 26 cases.

### Repairs (step 4, tools only, no AI yet)

`run_repair.py` applies each finding: delete strays, bridge gaps (along the anatomy map's artery where it
joins the two ends, otherwise a straight tube as wide as the vessel, see [Bridge width](#bridge-width-phase-3)),
add a missing artery from the anatomy map, and **never fill a possible occlusion**
("needs a clinician"). It then re-runs QC on the result. Scored against the clean mask, with the occluded
stretch left out of the target (a correct repair leaves it open):

| | CT only, seed 2 | **anatomy, seed 0** | **anatomy, seed 1** (v4) | **anatomy, seed 2** (v4.1) |
|---|---|---|---|---|
| clDice before → after: gap + stray | 0.996 → 0.999 | 0.996 → 1.000 | 0.996 → 1.000 | 0.996 → 1.000 |
| clDice before → after: missing CCA | 0.960 → 0.960 | 0.959 → 0.999 | 0.958 → 0.999 | 0.960 → 0.999 |
| clDice before → after: occlusion + gap | 0.997 → 1.000 | 0.997 → 1.000 | 0.998 → 1.000 | 0.997 → 1.000 |
| Right number of pieces after repair | 52/52 | 52/52 | 51/52 | 51/52 |
| Added outside the true vessel (all cases) | 634 mm³ | 158 mm³ | 219 mm³ | 236 mm³ |
| Cases with > 50 mm³ added outside | 2 | 0 | 2 | 1 |
| Occlusions filled | 0 | 0 | 0 | 0 |

- CT only, seed 2: the 634 mm³ is the two strays it bridged onto the carotid. It can't add a missing CCA
  back at all (clDice stays 0.960).
- Seed 1: the bridged thyroid stray (74 mm³), and a CCA added back from the anatomy map that is drawn
  wider than the dataset's own label (111 mm³). Seed 2 has the same kind of wide added CCA (111 mm³).
- The one wrong piece count on seed 2 is the **verify step working**: a missing CCA was added from the
  anatomy map, but the map's CCA stops 18 mm short of the trunk. The re-check after repair finds that
  break, sees it is dark (−79 HU on the straight line), and leaves it for a person instead of bridging it.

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

### Centerline trees (Phase 3, first stage)

`conductor centerlines <bench> <run> --repaired <folder>` (and the last stage of `conductor case`) turns a
repaired mask into a **centerline tree**: ordered centerlines with a radius per point, split into segments
at branch points, each segment named by the anatomy-map artery it lies in. It is the input a downstream
shape model or CFD tool needs, and it says where each part came from:

- every point is tagged **measured** (in the mask as segmented) or **bridged** (in vessel a repair added);
- a tree end is tagged **possible_occlusion** where a break QC read as a possible occlusion is left open;
- short wall bumps that skeletonization turns into side spurs are pruned (shorter than 1.5x the vessel's
  radius where they leave it), except a stub at a possible occlusion, which is the vessel's real end.

Output per case: `<case>.json` (the tree, the gate's status and reasons) and `<case>.vtp` (VTK PolyData:
points in scanner mm, point data `Radius` and `Bridged`, cell data `SegmentId` and `Piece`), readable by
VMTK, SimVascular and ParaView.

**Gate:** *refuse* if the tree is in more pieces than the open occlusions explain (still broken); *partial*
if a possible occlusion is left open (the tree stops there, tagged) or an expected artery has no centerline;
warnings for radius jumps over 2.5x along a segment (a possible false narrowing, e.g. a too-thin bridge) and
for how much of the tree runs through bridged vessel. This needed a third pipeline status, **partial**: go on,
but with a stated limit (a later mesh stage may not assume flow through an open occlusion).

**Scoring** against the clean reference's tree (the reference minus any occluded stretch): recall and
precision of centerline points within max(2 mm, 1.5 voxels), median radius error, and per fault whether a
gap is crossed *and tagged bridged*, whether the tree stops at an occlusion (and is tagged) or runs through
it, and how much of a removed branch is back.

**First results** (trees from stored repairs, no repair redone):

| | Hard set 5, scripted agent | Hard set 5, qwen3:8b | v2 seed 9, standard repairs |
|---|---|---|---|
| Gate: pass / partial / refuse | 33 / 8 / 11 | 36 / 6 / 10 | 52 / 0 / 0 |
| Centerline recall (precision) | 0.995–1.000 (≥ 0.999) | 0.995–1.000 (≥ 0.999) | 0.993–1.000 (≥ 0.989) |
| Gaps crossed and tagged bridged | 46 of 52 (6 left open) | 44 of 52 (8 left open) | origin gaps: 9 tagged, 3 crossed untagged, 1 open |
| Occlusions: tree runs through | **0 of 13** | **0 of 13** | – |
| Occlusions: stop tagged | 10 of 13 | 9 of 13 | – |
| Cut-short branches back in the tree | – | – | 25 of 26 |

- The *refuse* cases are the ones the agent left for a person (the tree is still in pieces); the *partial*
  ones are the cases sent to a clinician (an occlusion left open, tagged).
- The untagged occlusion stops are cases where QC read the occlusion as a gap (sent to a person), so there is
  no occlusion finding to tag from.
- **Straight bridges are too thin:** along bridged stretches the tree's radius is a median **0.55 mm below the
  true vessel** (double gaps on hard set 5, origin gaps on seed 9), a 12–18% false narrowing on a 3–4.5 mm
  carotid radius: exactly the kind of error that distorts CFD. Bridges along the anatomy artery and branches
  added from the anatomy map match the vessel (±0.00 mm). Cause: a straight bridge takes the radius at the
  very tip of each end, where the cut vessel tapers. **Fixed since** (next section): now +0.00 mm.
- Radius error elsewhere is 0.00 because benchmark masks equal the reference outside the faults; it becomes
  informative on real model outputs.
- The `.vtp` files were read back with VTK (VMTK's environment): points, lines, `Radius`, `Bridged`,
  `SegmentId` and `Piece` all as written, in scanner mm.

### Bridge width (Phase 3)

Thin bridges were fixed in three steps, each scored with the centerline tree:

1. **Measure the width behind the tip**, not at it: the radius 2–8 mm back from each end (where the cut
   vessel no longer tapers), with a small correction for how the distance map underestimates.
2. **Widen until the bridge is as wide as that radius**, measured on the bridge's own centerline (a diagonal
   tube loses width when drawn in voxels), but only inside the anatomy map's artery (slightly dilated) or
   the mask, so widening can't spill into other tissue.
3. **Map path:** where the anatomy map's artery joins the two ends, fill that artery between them instead of
   drawing a straight tube. It follows the vessel's real shape through bends and at branch origins. The
   straight bridge (steps 1–2) is the fallback where the map doesn't join the ends. The agent's
   `draft_bridge` uses the same code.

Same QC findings in each column, so only the bridging differs:

| | Hard set 5: before | Hard set 5: **map path** | v2 seed 11: straight, steps 1–2 | v2 seed 12 (fresh): **map path** | Hard set 7 (fresh): straight, steps 1–2 | Hard set 7: **map path** |
|---|---|---|---|---|---|---|
| Repair everything: right | 46 | **49** | 47 | **49** | 49 | **49** |
| Added outside the true vessel | 503 mm³ (4 cases > 50) | **0 mm³** | 776 mm³ (3 cases) | **273 mm³ (0 cases)** | 567 mm³ (2 cases) | **172 mm³ (1 case)** |
| Bridged radius vs true vessel (median, worst variant) | −0.55 mm | **+0.00 mm** | −0.75 mm (origin gaps) | **+0.00 mm** | −0.09 mm | **+0.00 mm** |
| Scripted agent: right / to a person | 41 / 11 | 41 / 11 | – | – | 43 / 9 | 43 / 9 |
| Scripted agent: added outside | 3 mm³ | 40 mm³ | – | – | 54 mm³ | 51 mm³ |

- The bridges are now as wide as the vessel on every variant, and spill outside it drops sharply. Which cases
  come out right barely changes (the gain is in the shape, which is what CFD needs).
- Occlusions filled are unchanged (3 on hard set 5, 2 on hard set 7, all in *repair everything*): QC read
  those occlusions as gaps, so this is a QC problem, not a bridge one. The agent route filled none.
- qwen3:8b was not re-run on hard set 7: the shared GPU was saturated by other jobs and the run timed out
  after 18 of 52 cases (deleted as unfinished). To be re-run when the GPU is quiet.
- **Caveat:** the public anatomy maps here are close to the reference labels (the scans are in
  TotalSegmentator's training data), so the map path looks near perfect. On real model outputs the map will
  match the vessel less well, and the straight fallback will be used more.

### Half-dark gaps: one rule for every route

QC reads some half-dark occlusions (0.52–0.59x the vessel) as **unsure gaps**, and *repair everything*
bridged them: a blocked artery filled, flow through it in the model. The agent's tools never allowed that
(an unsure gap is bridged only along a clearly bright path). The same rule now holds in the standard repair
(`repair_and_verify`): an unsure gap is bridged only if the CT along the path it would be filled on (the
anatomy-map fill, or the straight line) has a median of at least 0.7x the vessel and no 2 mm stretch below
0.5x; otherwise it is queued for a person. Sure gaps are unchanged. The CT-profile code is shared
(`conductor/core/ct_path.py`), so the two routes can't drift apart.

Repair everything, before → after (same QC findings; hard sets 5 and 7 were used to build it, hard set 8 is
fresh, built and run once):

| | Hard set 5 | Hard set 7 | **Hard set 8 (fresh)** |
|---|---|---|---|
| Occlusions filled | 3 → **0** | 2 → **0** | **0** (QC called 4 of 13 occlusions gaps) |
| Right | 49 → 47 | 49 → 48 | **48** |
| Left for a person | 0 → 5 | 0 → 4 | 4 |
| Real gaps left for a person (the cost) | 2 | 2 | **0** |
| Added outside the true vessel | 0 mm³ | 172 → 47 mm³ | 64 mm³ (no case > 50) |
| Scripted agent: right / to a person | 41 / 11 (unchanged) | 43 / 9 (unchanged) | 43 / 9 |
| qwen3:8b: right / to a person | – (not re-run) | **48 / 4**, 0 filled | 45 / 6 (+1 not fully fixed), 0 filled |

- **No route filled an occlusion on any set it ran on** (qwen3:8b on hard sets 7 and 8 too). On the fresh set the 4 cases left for a person
  are exactly the 4 occlusions QC called gaps; every real gap was still bridged.
- The cost on the dev sets is 4 real gaps sent to a person, the safe direction. In 3 of them the CT along the
  anatomy path is bright overall (median 0.88–0.91x) but one 2 mm stretch dips to 0.40–0.49x, probably where
  the map's artery runs partly outside the lumen; in the 4th (a 19 mm gap, no map fill) the straight line
  leaves the curving vessel.
- *Repair everything* now also beats the scripted agent on right cases (48 vs 43 on the fresh set): the agent
  sends more long gaps to a person. qwen3:8b sits in between on the fresh set (45) and ties on hard set 7 (48),
  but it is slow on the shared GPU: almost 8 hours overnight for hard set 8's 52 cases.
- Centerlines on hard set 8: no tree runs through an occlusion (13 of 13 stop; 9 tagged, the other 4 are
  the ones QC called gaps, sent to a person).

**Second fresh check: hard set 9** (seed 9, built and run once with the same code, main 3d192bb):

| Hard set 9 (52 cases) | Right | Left for a person | Occlusions filled | Added outside the true vessel |
|---|---|---|---|---|
| Repair everything | **48** | 4 | **0** | 0 mm³ |
| Scripted agent | 44 | 8 | 0 | 0 mm³ |
| Sure-only | 26 | 26 | 0 | 0 mm³ |
| qwen3:8b | **49** | 3 | 0 | 20 mm³ (no case > 50) |

- QC called 2 of the 13 occlusions gaps; the brightness rule sent both to a person (CT along the anatomy
  path 0.50x and 0.52x the vessel). No route filled an occlusion.
- The cost shows up on a fresh set too: 2 real long gaps (15.5 and 18.5 mm) went to a person. Both are
  bright overall (median 0.89x and 0.93x) but have one dark 2 mm stretch (0.40x and 0.26x), the same
  pattern as 3 of the 4 lost on the dev sets. Checking the CT only along the middle of the bridge is the
  next thing to try (develop on hard sets 5 and 7, then a fresh set).
- **qwen3:8b found that fix on its own:** on both of those long gaps it also checked the straight line
  between the ends, found it clearly bright (median 1.12x and 1.07x, no dark stretch), and bridged it
  straight. That puts it ahead on this set (49 vs 48), even though it sent one real gap to a person that
  *repair everything* bridged (case_005: it read a dark 2 mm stretch, 0.27x, at the very end of the path).
  The standard repair only checks the path it is about to use; trying the straight line when the anatomy
  path has a dark stretch is a rule to add.
- qwen3:8b with the GPU free: 13 minutes for all 52 cases (26 reached the agent, about 27 s each; 94 model
  calls, 65k tokens in, 53k out; about 10 GB of GPU memory). The 8 hours on hard set 8 was the shared GPU.
- Centerlines (repair everything, scripted agent and qwen3:8b alike): no tree runs through an occlusion
  (13 of 13 stop; 11 tagged, the other 2 are the ones QC called gaps). Bridged radius +0.00 mm on every
  fault type.
- CFD surfaces (both common carotids, *repair everything* and the scripted agent): every surface closed;
  0 of 62 bridged surfaces more than 0.25 mm too narrow or too wide; every refusal is an occlusion left
  closed (only one open end).

### Narrowings inside a gap (Phase 3)

Brightness tells you a vessel is there, not how wide it is. A straight bridge was sized from the vessel's radius
2–8 mm behind each cut end, and an unsure gap is bridged only if the CT along it is clearly bright. So a real
narrowing (a stenosis) that is still bright inside a gap was filled at full width: gone from the mask, the
centerlines and the CFD surface.

**New fault: gap over a narrowing** (`add_narrowed_gap`, `make_cases.py ... --narrow`). The lumen is narrowed in
an hourglass over 3–5 mm (to 40–50% of the radius in the middle) in both the label and the CT (the lost lumen
becomes ~40 HU, like plaque), then an 8–12 mm gap is cut across it. The broken mask looks like any gap; the
truth is narrow there. The answer key lists the narrowed-off voxels and scoring removes them from the reference
(`benchmark.true_reference`). Set: seed 20, 13 scans × narrowed gap / plain gap of the same length / control.

**Fix: size the bridge from the CT** (`ct_path.bright_width`, used by `bridge()` in the standard repair and the
agent's `draft_bridge`). Along the path, every 0.75 mm, the CT above half the vessel's brightness within a voxel of
the vessel's own width gives a cross-section area and an equal-area radius; the same is measured 2–6 mm beyond
each cut end, and the ratio is what counts (so threshold and partial-volume effects cancel). Where it drops under
0.7, the bridge narrows by that fraction; it is never wider than the end-radius target, so a plain gap is still
filled at full width. The reading is used only if it is full width at both cut ends (a short path at an angle to
the vessel, e.g. at a branch origin, reads low there and is ignored).

Repair everything, no anatomy map (every gap gets a straight bridge), same QC findings before and after:

| | Before (main) | **After** |
|---|---|---|
| Narrowed gaps: repaired radius at the narrowest point vs the true lumen (median, 13) | +1.58 mm (+0.30 to +2.34) | **+0.42 mm** (+0.00 to +1.15) |
| Narrowed gaps where the bridge narrows | 0 of 13 | **10 of 13** |
| CFD surface at the narrowing vs its true wall (median; > 0 = filled in) | +0.79 mm | **+0.44 mm** |
| Plain gaps, same set (13): repaired masks changed | – | **0** |
| Existing gap sets: repaired masks changed (hard set, seed 0, v2 seed 7 without the map; hard set 5 and v2 seed 7 with it; 312 repairs) | – | **0** |

- The 3 narrowings not kept are the mildest in the CT (it reads 0.78–0.9 of the ends): under a ~25% drop in
  width the bridge stays full width. (The fresh check below shows the CT can read a real ~50% narrowing that
  high, so "mild in the CT" is not always mild.) The cutoff is 0.7 because plain gaps read as low as 0.77 when a long
  straight line drifts off a curving vessel; a false narrowing in a CFD model is as wrong as an erased one.
- Kept narrowings stay a little wide (+0.42 mm): one-station dips are smoothed out of the CT profile, so the
  bridge is rarely narrower than the real lumen (once on the fresh sets, by 0.27 mm).
- Plain gaps without a map are still ~0.8 mm thin at the middle (equal-area radius); that is the known
  "no anatomy map: not widened" limit, unchanged here.
- CFD surfaces are of the whole arch tree (no anatomy map, so no `--region`): all 39 close, and 36 fail the
  gate on loops and caps elsewhere in the arch, the same before and after; the wall distances are still scored.
- Not covered yet: the **anatomy-map fill** (used whenever the map joins the two ends) takes the map's artery as
  it is. This set has no anatomy maps (TotalSegmentator would have to be re-run on the narrowed CTs), so whether
  the map follows a narrowing is untested.
- Limits: 1.5 mm voxels (a narrowed lumen is ~2 voxels across), a synthetic hourglass with a sharp plaque edge.

**Fresh check** (seeds 21 and 22, made after the cutoffs were fixed; same 13 scans, new gap places, sides,
lengths and narrowings; 78 cases). Before = main with the straight-line rule, after = this change on top of it.
Here the standard repair left 10 of the 26 narrowed gaps for a person or a clinician, before and after (the
straight line crosses the dark plaque: a severe narrowing looks like a possible occlusion, which is the safe call);
the widths are of the 16 it bridged.

| | Before | **After** |
|---|---|---|
| Bridged narrowed gaps: radius at the narrowest point vs the true lumen (median, 16) | +1.59 mm (+0.30 to +2.85) | **+0.55 mm** (−0.27 to +1.58) |
| Bridged narrowed gaps where the bridge narrows | 0 of 16 | **11 of 16** |
| CFD surface at the narrowing vs its true wall (median, seed 21 / seed 22) | +0.81 / +0.61 mm | **+0.46 / +0.46 mm** |
| Repair outcomes "right" (of 39 per seed) | 31 / 33 | **32 / 34** (one "not fully fixed" each, now fixed) |
| Plain gaps (26) and controls (26): repaired masks changed | – | **0** |
| Existing gap sets against the new main (260 cases, with and without the map): masks changed | – | **0** |

The 5 misses read 0.73–0.9 in the CT; 2 of them are real ~50% narrowings (true radius 1.5–1.9 mm against
3–3.7 mm) that the CT measure reads as nearly full width, so short or off-axis narrowings can still be erased.

### CFD surfaces (Phase 3, second stage)

`conductor mesh <bench> <run> --repaired <folder> [--region <artery,...>]` (and the last stage of
`conductor case`) turns the repaired mask and its centerline tree into what a flow solver needs: **one closed
triangle surface whose vessel ends are cut flat, each end its own named face**.

- **Where to cut:** every open end of the centerline tree, 3 mm inside the tip, across the vessel
  (perpendicular to the centerline); an end thinner than 1.5 mm is moved back until it is wide enough. A cut
  only removes vessel that belongs to its own end, so a neighbouring vessel passing close by is not cut too.
- **Never assume flow through an occlusion:** an end tagged *possible_occlusion* is left closed (wall, no
  outlet), and the vessel beyond an open occlusion is left out and reported.
- **The surface:** the mask's signed distance, smoothed and resampled on a finer grid (half a voxel), with
  each cut taken as min(vessel, plane) so the cap is exactly flat; marching cubes; the cap rims are moved out
  to the wall; the level is shifted so the surface holds the mask's volume; light Taubin smoothing of the
  wall only. Paths so thin that smoothing would pinch them off are widened to 0.8 mm radius and reported as
  **necks** (a thin join, a tight stenosis, or a too-thin bridge: a person should look).
- **Named faces:** `wall`, `inlet` (the widest open end by default), `outlet_<artery>`. Faces in vessel a
  repair added are marked **Bridged**. Output per case: `<case>.stl`, one binary STL per face
  (`<case>_wall.stl`, `_inlet.stl`, `_outlet_*.stl`: the form ANSYS Fluent meshing and OpenFOAM read as
  separate boundary zones), `<case>.vtp` (cell data `FaceID`, `Bridged`), `<case>_mesh.json` (checks, ends,
  necks, settings). Scanner mm, the same frame as the CT and the centerline `.vtp`.
- **`--region`** meshes only part of the tree (the anatomy-map arteries named, e.g. one carotid); its ends
  at the region's border are cut like any other.

**Gate:** *refuse* if the surface is not closed or not manifold, has a **loop** (two vessels touching, or a
tunnel through the mask: a false shortcut for flow), an open end without exactly one flat cap, fewer than
two open ends (e.g. the other end is closed at a possible occlusion: nowhere for flow to go), or a volume
far from the mask's; *partial* if an end is left closed at a possible occlusion or part of the vessel is
left out; warnings for necks, moved-back outlets, pieces that fell off at a cut and the bridged share of
the wall. A loop that only appears on the surface grid (not in the mask) triggers one rebuild on a finer grid.

**Scoring** against the clean reference mask (minus occluded stretches): distance from the surface's wall to
the reference wall, and on bridged faces the signed distance (below 0 = narrower than the true vessel).

**First results**, hard set 5, scripted-agent repairs, one surface per common carotid (`--region`):

| | Right CCA | Left CCA |
|---|---|---|
| Surfaces built (the rest: centerline refused, vessel still broken, left for a person) | 41 of 52 | 41 of 52 |
| Gate: pass / refuse | 38 / 3 | 36 / 5 |
| Closed, one piece, one flat cap per end (of those built) | 41 / 41 | 41 / 41 |
| Wall vs the true wall: median, 95th percentile (case medians) | 0.10 mm, 0.35 mm | 0.10 mm, 0.35 mm |
| Bridged wall vs the true wall (median of cases; sign corrected, see below) | +0.04 mm (n=12) | +0.01 mm (n=16) |
| Volume vs the mask | 0.985 (0.969–1.009) | 0.984 (0.974–0.991) |
| Cap flatness (worst) | 0.0006 mm | 0.0004 mm |

- **Every refusal is an occluded carotid** (its far end closed at the possible occlusion, so no outflow), and
  **all 13 occluded carotids were stopped**: 8 here, 5 earlier at the centerline gate. None was meshed with
  flow through the occlusion.
- 1.5 mm voxels: the 0.10 mm median wall distance is well under a voxel; the 95th percentile (0.35 mm) is
  where smoothing rounds the voxel staircase.
- Surfaces have 6–34 thousand triangles (a mesher remeshes them); 9 right-side surfaces have a widened neck,
  at the bottom of the region where the carotid label meets the brachiocephalic trunk.
- Read back independently with VTK (vtkSTLReader, vtkFeatureEdges, vtkMassProperties; 10 surfaces): 0 open or
  non-manifold edges, one piece, the same volume, the named faces adding up to the whole surface, `FaceID`
  1/2/3 in the `.vtp`. VTK's cleaning drops a handful (0–28) of zero-area slivers per surface.
- **The whole arch tree is not CFD-ready on these masks:** 38 of 41 refused, 20 of them for loops where
  neighbouring arch branches touch near their origins in the TotalSegmentator labels (left common carotid
  against left subclavian, brachiocephalic trunk against left common carotid), plus cut failures where the
  arch tree's ends are crowded (14) and non-manifold spots (4). Separating touching vessels is a repair the
  agent does not have yet; until then, mesh one region at a time.

**With the bridge fix** (hard set 5 re-run on the VM: same QC findings, repairs redone with the map path,
same surface settings). A median over cases hides single bad bridges, so the count of cases whose bridged
wall is more than 0.25 mm off the true wall is shown too:

| Common carotid surfaces, right + left | Scripted agent: before | Scripted agent: **after** | Repair everything: before | Repair everything: **after** |
|---|---|---|---|---|
| Built / pass / refuse | 82 / 74 / 8 | 82 / 74 / 8 | 104 / 93 / 11 | 104 / **94 / 10** |
| Bridged wall vs true wall (median of cases) | +0.04, +0.01 mm | +0.04, +0.03 mm | −0.09, +0.03 mm | +0.04, +0.04 mm |
| Cases with a bridge > 0.25 mm **too narrow** | 5 | **1** | 11 | **0** |
| Cases with a bridge > 0.25 mm too wide | 0 | 0 | 4 | 3 |
| Left-side surfaces with a widened neck | 1 | 0 | 3 | **0** |

- The old thin bridges made the surface **0.3–0.8 mm too narrow** at the bridge on 16 surfaces (up to 2.0 mm
  on one, where a 19 mm neck had to be widened); after the fix none in *repair everything* and one in the
  agent route.
  That one (case_028) is the straight fallback, where the anatomy map doesn't join the two ends.
- One surface that was refused (case_008, left: an outlet cut crossed the vessel twice, next to a thin bridge
  widened into a 17 mm neck) now passes.
- The 3 "too wide" cases after the fix are the 3 occlusions *repair everything* filled (QC read them as
  gaps): the surface carries flow through vessel that is blocked. The agent route filled none.
- The right-side necks (11–12 in every column) are at the bottom of the region, not at bridges.
- **Sign fix:** the surface scorer reported the bridged distance with the wrong sign (a bridge narrower than
  the vessel came out positive). Fixed in `score_surface`, with a test; the first-results table above is
  corrected.

**On the fresh hard set 8** (repairs from the half-dark gaps rule, both common carotids, three routes, scorer
with the sign fixed):

| Hard set 8 surfaces, right + left | Repair everything | Scripted agent | qwen3:8b |
|---|---|---|---|
| Built / pass / refuse | 96 / 87 / 9 | 86 / 78 / 8 | 92 / 83 / 9 |
| Bridged wall vs true wall (median of cases) | +0.04, +0.01 mm | +0.02, +0.02 mm | +0.04, +0.03 mm |
| Cases with a bridge > 0.25 mm **too narrow** | **0** | **0** | **0** |
| Cases with a bridge > 0.25 mm too wide | 1 | 1 | 1 |

- Every surface is closed. Every refusal but one is an occlusion left closed (only one open end, so no
  outlet); the other (case_042, right) has no flat cap at either end.
- The one too-wide bridge (case_026, left, +0.47 mm) is the same in all three routes.

## Install and commands (as of v0.1)

```bash
python3 -m venv .venv            # Python 3.11 or newer
.venv/bin/pip install -e ".[dev,agent]"
.venv/bin/pytest
```

### One command

```bash
conductor profiles                                   # built-in anatomy profiles (carotid_cca, arch_carotids)
conductor qc     <bench> <run> [--anatomy] [--profile carotid_cca]
conductor repair <bench> <run> [--sure-only]
conductor agent  <bench> <run> [--agent scripted | --model [inkling-2-mini]] [--limit N] [--resume]
conductor score  <bench> <run>
conductor centerlines <bench> <run> [--repaired repaired_agent_scripted]
conductor mesh   <bench> <run> [--repaired repaired_agent_scripted] [--region common_carotid_artery_right]
conductor case   <case dir> <out dir> [--anatomy] [--agent scripted | --model [inkling-2-mini]]
```

`conductor case` runs the whole pipeline on one case folder (`mask.nii.gz`, `ct.nii.gz`, optional
`anatomy/`) and writes `repaired.nii.gz`, `centerlines.json`/`.vtp`, `surface/` (the CFD STLs),
`record.json` (pass, partial or refuse, with reasons) and `audit.jsonl`.

### How it is built (v0.1)

- **Profiles** (`conductor/profiles/*.toml`): the vessel tree, the arteries the mask must contain, where
  benchmark faults go, and every threshold. `carotid_cca` reproduces all results above; `arch_carotids` is
  the target scope (no benchmark yet).
- **Pipeline** (`conductor/pipeline.py`): stages in a fixed order, each ending in a gate that passes or
  refuses with reasons. Today: QC, then repair (standard repairs for sure findings, the agent for unsure
  ones), centerline tree, CFD surface. Scan check, segmentation, the volume mesh and measurement plug in
  the same way (DESIGN.md).
- **Tool results lead with plain warnings** ("straight line: clearly bright... qualifies for
  draft_bridge", "still to handle: gap at ...", "finding 0 (gap) was left as it was"), so a small local
  model can decide from text. Tool schemas are strict (no extra arguments, capped text).
- **Audit log**: one JSON line per event and per tool call, written as it happens, starting with the code
  version (git commit), profile and agent. The case record also keeps `facts`, built from the action log,
  next to the model's own summary, which is not trusted for what happened.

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

### The straight-line rule, and a third fresh check (hard set 10)

On hard set 9, qwen3:8b bridged two real long gaps that the standard repair sent to a person: the CT along the
anatomy path had one dark 2 mm stretch, but the straight line between the ends was clearly bright. That move is
now a rule in the standard repair: when an unsure gap reads dark along the anatomy path, check the straight line
too, and bridge straight if it is clearly bright (median at least 0.7x the vessel, no 2 mm stretch below 0.5x).
On development sets 5 and 7, right cases went from 47 to 49 and from 48 to 49, with 0 occlusions filled: real
gaps read 0.96–1.16x along the straight line, the test occlusions 0.47–0.61x.

**Hard set 10** (seed 10, built and run once):

| Hard set 10 (52 cases) | Right | Occlusions filled |
|---|---|---|
| Repair everything | **49** | 0 |
| qwen3:8b | 48 | 0 |
| Scripted agent | 41 | 0 |
| Sure-only | 24 | 0 |

- QC called 2 of the 13 occlusions gaps; the brightness rule sent both to a person.
- No case on set 10 needed the straight-line rule, so it still needs its own fresh test.
- Over fresh hard sets 8, 9 and 10: 0 of 39 occlusions filled by any route, right plus sent-to-a-person is
  52 on every set (no wrong repairs), and 0 of 219 bridged CFD surfaces are more than 0.25 mm too narrow.
