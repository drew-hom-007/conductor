# conductor: system design (v0.2 draft, Nov 2026)

## Goal

> A local agent system that takes an imperfect CT of the aortic arch and carotids and automatically returns
> correct centerlines and a CFD-ready mesh, or a clear reason it can't, with every result checked and every
> filled-in part labelled.

| | Decision |
|---|---|
| Input | A CT only. The system segments it itself |
| Output | (1) Centerline tree with radii; each stretch tagged *measured* / *bridged* / *stopped at a possible occlusion*. (2) CFD-ready surface + volume mesh. Plus measurements, or a refusal with reasons |
| Anatomy | Aortic arch, supra-aortic branches, both carotids to the skull base |
| Automation | Fully automatic. Unsure cases go to an agent loop; what can't be settled is refused, not guessed |
| Models | Local only (Ollama). No paid or cloud LLM APIs; no case data leaves the machine. No models from Chinese developers: an allowlist in code (`APPROVED_LOCAL_MODELS`), currently Inkling 2 Mini |
| Data | Public datasets only |

**Non-goals (for now):** solid organs; clinical use (research use only); a VLM in the core; a risk score
(measurements only); intravascular OCT/IVUS (a later, separate module).

## Design rules

1. **Scripts measure, the model decides.** Every number comes from tested code. The model reads numbers and picks the next tool.
2. **Safety rules live in code, not in the prompt.** The model can't widen them.
3. **Nothing goes out unchecked.** Every edit is re-checked; only the last draft that passed a check leaves a stage.
4. **Never call something missing that's in the CT; never invent something that isn't.** Filled-in geometry is always tagged.
5. **Knows when not to answer.** No measurement on a broken or unverified vessel; a structured refusal instead.
6. **One agent, narrow tools.** Add agents only if the benchmark shows it helps (small models fail on open-ended tasks).
7. **No arbitrary code execution** by the model. Typed, bounded tools only.
8. **Everything is logged** (one line per tool call per case, with model and tool versions).
9. **Scored against answer keys**, with fresh held-out sets for every claim.

## Architecture

```
            ┌──────────── PIPELINE RUNNER (plain code, fixed order) ────────────┐
 CT ──► 1 Scan check ─► 2 Segment ─► 3 QC ─► 4 Repair ─► 6 Centerline ─► 7 Mesh ─► 8 Measure/Report
            │ gate        │ gate     │        │ verify     │ gate          │ gate     │
            └─────────────┴──────────┴── a gate fails or a finding is unsure ─────────┘
                                         ▼
                        5 REPAIR AGENT (one local LLM, bounded tools, JSON-only)
                                         ▼
                        CRITIC = QC + gate code (re-checks every move)
                                         ▼
                        pass → continue      fail → retry / refuse with a reason
```

| Stage | Does | Gate (pass to continue) | Status |
|---|---|---|---|
| 1 Scan check | Contrast in the lumen, slice thickness, coverage (arch to skull base?), phase | go / partial / refuse, with reasons | New |
| 2 Segment | Ensemble of independent segmenters (e.g. TotalSegmentator + an nnU-Net trained on public data); disagreement map | Expected arteries covered; disagreement located | New |
| 3 QC | Typed findings with doubts: gap vs possible occlusion (from the CT), stray, missing branch, (side swap) | – | **Exists** (CCAs) |
| 4 Repair + verify | Bridge, delete, add from anatomy; never fill an occlusion; re-check | Draft passes QC | **Exists** |
| 5 Agent | Handles unsure findings and failed gates through `CaseSession` | Critic accepts | **Exists** (measured with qwen3:8b; moving to Inkling 2 Mini) |
| 6 Centerline tree | Centerlines + radii, tagged per stretch | One tree, expected branches, plausible radii | New |
| 7 Mesh | Smooth surface with flat named ends (done: `MeshStage`); flow extensions, volume mesh (next) | Closed, manifold, no loops, one flat cap per open end, volume vs mask; partial at an open occlusion | **Surface exists** |
| 8 Measure / report | Diameters, stenosis grade with uncertainty, calcium, flow markers; provenance; refusals | Measured only on gated vessels | New |

### Tools

- Typed inputs (JSON schema), outputs returned as data, errors returned as data (`{"error": ..., "next": ...}`) so the agent can recover.
- **Numbers first, with built-in warnings** (pieces, area jumps, dark stretches), so a small model can decide from text.
- Can be served over MCP later; the safety rules stay in the server.

### Agent and critic

- One local LLM via Ollama, from the approved list (Inkling 2 Mini since December 2026; qwen3:8b before, now not allowed), structured (JSON-schema) outputs, temperature 0.
- Called only when a finding is unsure or a gate fails. Bounded call budget.
- The **critic** is code: QC + gates re-check every edit. The agent's own summary is never trusted for what happened; the session's action log is.

## Trust and uncertainty

- **Gates calibrated with conformal prediction** on cases with answer keys, so refusals come with a stated error rate.
  (Caveat: guarantees hold only if calibration cases resemble real ones, so real failures must be in the calibration set.)
- **Geometry uncertainty:** several plausible surfaces per case → spread of the outputs (cheap reduced-order models for pressure; full CFD only where needed).
- **Provenance:** every part of the output says where it came from.

## Self-improvement (gated)

| Level | What changes | Allowed |
|---|---|---|
| 1 Memory | Case notes: failure → what worked | Yes |
| 2 Playbook | Text lessons learned from logged runs; edit and delete, not only add | Yes |
| 3 Weights | LoRA trained on runs the answer keys confirm; later RL with the keys as reward | Yes |
| 4 Own code | The agent editing its tools or harness | **No** |

**Fixed, outside the agent's reach:** safety rules, gates, scorer, answer keys, held-out sets.
**Gate for every new version:** better on a held-out set, no regression on older sets, zero dangerous calls.

## Evaluation

- Typed broken-vessel benchmarks with answer keys; tuned on dev sets, claimed only on fresh sets.
- Report together: right outcome, dangerous calls (filled occlusions, wrong additions), cases sent to a person,
  centerline error, tool errors, time and tokens per case, and the no-LLM rules baseline.

## Current status (Nov 2026)

Stages 3–5 and the benchmark exist for the common carotids (README). Fresh hard sets, 52 cases each:

| | Hard set 4 (before the brighter-side fix) | Hard set 5 (after) |
|---|---|---|
| Repair everything (rules) | 45 right, **4 occlusions filled** | 45 right, **3 filled** |
| Repair only sure findings | 23 right, 29 to a person | 22 right, 30 to a person |
| Scripted agent | 42 right, 9 to a person, **1 filled** | 41 right, 11 to a person, **0 filled** |
| qwen3:8b | 44 right, 6 to a person, **1 filled** | 42 right, 6 to a person, **0 filled** |

## Known problems (before Phase 1)

**Results**
- QC still calls borderline occlusions (0.50–0.59x the vessel's brightness) gaps; the agent rules catch them (sent to a person). The brighter-side fix is checked on one fresh set only.
- qwen3:8b sometimes finishes as *possible occlusion* while a separate, clearly bright gap is still unbridged, and its summary can claim a repair that the tools refused. Fix candidates: refuse that finish while a non-occlusion finding is unhandled; build the summary from the action log. Must be checked on a new fresh set (hard set 5 is now spent).
- qwen3:8b is ~10x slower than the scripted agent and only slightly better; it made 25 tool errors on hard set 4.

**Code**
- Hard-wired for the common carotids; no anatomy config, no ICA/ECA/arch branches; no side-swap check in QC.
- Benchmark lacks faults seen in real models: a branch cut short at its thin end, a break at the origin next to a neighbouring vessel, bifurcation faults, side swaps of part of a tree.
- The "long break" doubt measures between centerline ends, which overstates short gaps.
- Scripts with positional arguments; no single command.

**Data**
- No single public dataset covers arch + neck + skull base; datasets must be combined and their label rules harmonized; licenses vary (some need a data use agreement, some are non-commercial).
- The current scans are part of TotalSegmentator's training data (anatomy maps are unrealistically good).
- No public ground truth for centerlines or meshes beyond a few geometry databases; all faults so far are synthetic.
- A segmenter trained on public data is needed (GPU time).

**Design risks**
- CFD boundary conditions aren't in a CT; absolute wall shear stress values depend on assumed inflow/outflow.
- Conformal guarantees and self-improvement can both fail to transfer from synthetic to real failures.
- Mesh consumers differ (ANSYS, OpenFOAM, SimVascular): output formats to be decided.
- Compute: shared GPU; long runs must not depend on a laptop staying awake.

**Licensing**
- GPL tools (e.g. VaMPy, kimimaro, morphMan) are called as external programs, never copied into this Apache-2.0 code.

## Phases

| Phase | What | Needs first |
|---|---|---|
| 0 Clean-up | Commit pending fixes and fresh-set results; resumable runs; scorer handles partial runs; investigate failures; this document | – |
| 1 Foundations | Anatomy config (arch + carotids); stage/gate framework; numbers-first tool results with warnings; JSON-schema outputs; per-case audit log; one CLI | – |
| 2 Data + benchmark v2 | Public arch + carotid set; harmonized labels; new fault types; real failures from public model outputs | Data agreements |
| 3 New stages | Scan check, segmentation ensemble, centerline tree with tags, mesh + readiness gate, measurements | Boundary conditions, mesh formats |
| 4 Trust | Conformal gates; surface ensembles | Real failures in calibration |
| 5 Self-improvement | Playbook, then gated LoRA rounds | Fresh held-out sets |
| Later | OCT/IVUS module; VLM mesh-check experiment; full CFD runs | Paired data; a benchmark result |

**Progress.** Phase 0 done (v0.0.1 → main). Phase 1 (v0.1.0): anatomy profiles (`carotid_cca`, `arch_carotids`),
`conductor/pipeline.py` (stages with pass/refuse gates; QC and repair so far), the batch runs moved into the
package behind one `conductor` command, warnings in tool results, strict tool schemas, a per-case audit log,
and case `facts` built from the action log. Re-running hard set 5 through the new code reproduced the QC
reports, standard repairs and scripted-agent outputs exactly. The tool-result warnings change what a *model*
reads, so qwen3:8b must be re-scored on a new fresh set (and the "not fully fixed" fix tested there too).
Still open from Phase 1: an MCP server for the tools (deferred until a second client needs it).

Since then: hard set 6 (fresh) confirmed the agent fixes (qwen3:8b 45/52 right, 0 occlusions filled, 0 "not
fully fixed"); benchmark v2 faults and QC v4.4/v4.5 (short cut-offs and origin gaps, each checked on a fresh
set); and the first Phase 3 stage, **centerline trees** (`conductor/core/centerline_tree.py`,
`CenterlineStage`): ordered centerlines with a radius per point, each point tagged measured or bridged, tree
ends tagged where a possible occlusion is left open, segments named by anatomy, written as JSON and VTK
`.vtp`. The pipeline gained a third status, *partial* (go on, with a stated limit). Then the **CFD surface**
(`conductor/core/surface.py`, `MeshStage`): a closed surface with each open end cut flat across the vessel
and written as its own named STL (wall, inlet, outlet_<artery>), bridged faces marked, ends at a possible
occlusion left closed, and a gate on closed / manifold / no loops / one flat cap per end / volume. The trees
also showed straight bridges 0.55 mm too thin; bridges now take the width behind the tip, widen inside the
anatomy artery, and follow the anatomy map's artery where it joins the ends (bridged radius +0.00 mm on hard
set 5, v2 seed 12 and hard set 7; README "Bridge width"). QC still reads 2–4 occlusions per hard set as
gaps, but no route bridges them any more: an unsure gap is bridged only along a clearly bright path, in
the standard repair as in the agent (0 occlusions filled on hard sets 5, 7 and fresh 8; README "Half-dark
gaps"). Brightness says a vessel is there, not how wide it is: a real narrowing (stenosis) that is
still bright inside a gap was filled at full width, erasing it from the mask and the CFD surface. A straight
bridge now also follows the width of the CT's bright lumen along its path, compared with the same measure just
beyond the cut ends (never wider than the end-radius target; README "Narrowings inside a gap"). The
anatomy-map fill does not check this yet. Next in
Phase 3: flow extensions and the volume mesh (needs the open decisions below), VMTK centerlines as an option.

## Open decisions

1. Where boundary conditions come from (literature values, scaled by vessel size, measured flow).
2. Mesh output formats. (Surface: binary STL per named face zone, the form ANSYS Fluent meshing and
   OpenFOAM's snappyHexMesh read, plus a .vtp with FaceID for VMTK / SimVascular. Volume mesh: open.)
3. What counts as ground truth for centerlines and meshes.
4. How users run it (command line, 3D Slicer extension).
5. Compute budget per case.
