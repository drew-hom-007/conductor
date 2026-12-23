# conductor

**Find, explain and repair vessel segmentation failures in CT, then build checked centerlines and a CFD-ready surface.**

Segmentation models (nnU-Net, TotalSegmentator) can score a high Dice and still break a vessel into pieces,
and a broken vessel can't be measured or simulated. conductor takes a CT and a vessel mask and:

1. **checks** the mask and says what is wrong, where, and why (gaps, stray pieces, cut-off branches, possible blockages);
2. **repairs** what is clear with fixed rules, hands unsure findings to an AI agent with a few narrow tools, and checks every repair again;
3. **builds** a centerline tree (a radius at every point, each stretch tagged *measured* or *bridged*) and a closed
   surface with flat, named ends for a flow solver (STL per face).

Every stage ends in a gate that passes, passes with a stated limit, or refuses with reasons. Nothing moves on
until its gate passes, and anything unsure goes to a person.

**The one rule, enforced in code: never fill a blocked artery.** Filling one would put flow through a vessel
that has none, and every simulation built on it would be wrong. A break the CT shows as dark is left closed and
flagged for a clinician.

> **Status:** research code, v0.1. Scope today: the common carotids on public CT (TotalSegmentator dataset).
> The aortic arch with its branches and the volume mesh are next ([DESIGN.md](DESIGN.md)). Not for clinical use.

## Results

Tested on purpose-built broken masks: 13 public CTs, each with faults cut in four ways (a long gap plus a
stray piece close to the wall; a blockage darkened to 30–60% of the vessel plus a real gap; two gaps 12–20 mm
apart; an untouched control), so 52 cases per set, 39 broken. Each set below was built after the code was
frozen and run once.

| Cases right, of 52 | Fresh set 8 | Fresh set 9 | Fresh set 10 | Blockages filled |
|---|---|---|---|---|
| Rules + brightness check | 48 | 48 | 49 | **0 of 39** |
| AI agent (qwen3:8b, historical) | 45 | 49 | 48 | **0 of 39** |
| Scripted agent (same tools, no AI) | 43 | 44 | 41 | **0 of 39** |
| Repair only sure findings | – | 26 | 24 | 0 |

- **"Right"** means every gap joined, every stray removed, a blockage left closed and flagged, the right number
  of pieces, under 50 mm³ added outside the true vessel, and the case not sent to a person. With the rules +
  brightness check, every other case went to a person with the reason: **no wrong repairs on any set.**
- **Every blockage case also has a real gap in the same scan**, so a route has to bridge one break and refuse
  another a few centimetres away. The first check mistook 8 of the 39 blockages for gaps; the brightness check
  during repair caught all 8.
- **CFD surfaces:** every surface closed; 0 of 219 bridged surfaces more than 0.25 mm too narrow (a too-thin
  bridge reads as a false narrowing in a flow model).
- **Real narrowings inside a gap** (a separate test: a stenosis cut across, still bright on CT): a straight
  bridge follows how wide the CT's bright lumen is, so on fresh sets the bridge at the narrowest point is
  +0.55 mm too wide (median, was +1.59 mm at full width) and 11 of 16 narrowings are kept; plain gaps are unchanged.
  2 real ~50% narrowings were still filled in, and the anatomy-map fill does not check width yet.

**Limits:** the faults are synthetic, and the test blockages are darkened evenly. TotalSegmentator was trained on
these scans, so its anatomy maps are better here than on new scans. Calcified plaque, which is bright on CT and
could make a blockage look open, is not tested yet. Surfaces were scored on the common carotids only. The full
history, including the sets used to build the rules and what went wrong on them, is in
[docs/RESULTS_LOG.md](docs/RESULTS_LOG.md).

## How it decides: gap or blockage

With contrast, an open artery is bright on CT. In every break, the check compares the CT brightness inside the
break with the vessel next to it:

- **below 0.5x the vessel:** a possible blockage. Never bridged; sent to a clinician.
- **above it, with no doubts:** a gap, bridged by the standard repair.
- **unsure** (brightness within 0.15 of the cutoff, few samples, a long break, no CT or anatomy map): bridged only
  if the CT along the path the bridge would fill is clearly bright (median at least 0.7x the vessel, no 2 mm
  stretch below 0.5x), along the anatomy map's artery or else the straight line. Anything else goes to a person.

The anatomy map (TotalSegmentator's labels for the same CT) tells a stray in a vein or the thyroid from a
cut-off piece of artery, shows where a missing artery should be, and gives the path a bridge follows. It never
decides gap versus blockage: an anatomy model may draw an artery straight through a real blockage.

## The AI agent

Only cases with an unsure finding reach the agent. It drives one case through 9 tools: list the findings, look
closer (CT brightness along a break; what tissue lies at a spot), edit a draft (bridge, delete a stray, add a
missing artery), re-check the draft, go back, and finish as `repaired`, `needs_person` or `possible_occlusion`.
The safety rules live in the tools, not in the prompt: no bridge where the CT is dark, no edit before looking,
no `repaired` without a clean check after the last edit, a call budget, and every call logged. The agent has no
shell, network or file access. A scripted agent with the same tools and fixed rules is the fallback and the
baseline the AI has to beat.

The agent runs on a **local model** served by [Ollama](https://ollama.com), through the Anthropic Python SDK
(Ollama accepts the same Messages API), so no case data leaves the machine. The same code can talk to Claude
with an API key, for public data only.

**Model policy (December 2026):** local models must be on an approved list (`APPROVED_LOCAL_MODELS` in
[conductor/agent/model.py](conductor/agent/model.py)); anything else, including renamed fine-tunes and
community re-uploads, is refused before the first model call. No models from Chinese developers. Today the list
holds only [Inkling 2 Mini](https://ollama.com/library/inkling-2-mini) (Thinking Machines, Apache 2.0; 26B
parameters, 5.4B active; about 20 GB). The AI results above were measured with qwen3:8b before this policy;
Inkling 2 Mini has to be re-run on the same sets before its numbers count.

## Quick start

```bash
git clone https://github.com/drew-hom-007/conductor.git && cd conductor
python3 -m venv .venv                       # Python 3.11 or newer
.venv/bin/pip install -e ".[dev,agent]"
.venv/bin/pytest                            # all tests run on small synthetic shapes, no data needed
git config core.hooksPath .githooks         # turn on the data-safety commit hook
```

**One case:** a folder with `mask.nii.gz`, `ct.nii.gz` and optionally `anatomy/` (TotalSegmentator label maps):

```bash
.venv/bin/conductor case <case dir> <out dir> --anatomy --agent scripted
```

It writes `repaired.nii.gz`, `centerlines.json` and `.vtp` (VMTK, SimVascular and ParaView read it),
`surface/` (one STL per named face: wall, inlet, outlets), `record.json` (pass, partial or refuse, with reasons)
and `audit.jsonl` (every step and tool call).

**The public benchmark** from the [TotalSegmentator dataset](https://zenodo.org/records/10047292) (CC BY 4.0;
downloaded, never committed):

```bash
python examples/public_demo/select_cases.py <dataset dir> selection.csv            # 13 of the 102 small-subset scans pass
python examples/public_demo/make_cases.py <dataset dir> selection.csv bench 10 --hard
.venv-ts/bin/python examples/public_demo/run_totalseg.py anatomy bench             # optional, separate TotalSegmentator env
.venv/bin/conductor qc     bench run1 --anatomy
.venv/bin/conductor repair bench run1                      # or: conductor agent bench run1 --agent scripted
.venv/bin/conductor score  bench run1
.venv/bin/conductor centerlines bench run1
.venv/bin/conductor mesh   bench run1 --region common_carotid_artery_right
```

Answer keys are written apart from the cases, and the checks never open them. To use the AI agent, install
Ollama, `ollama pull inkling-2-mini`, and pass `--model` instead of `--agent scripted`.

All commands:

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

## How the code is laid out

| Part | What it does |
|---|---|
| `conductor/core/qc.py` | Finds what is wrong without the answer key, with a list of doubts for each finding |
| `conductor/core/repair.py` | Bridges gaps, deletes strays, adds missing arteries, never fills a possible blockage, re-checks |
| `conductor/core/ct_path.py` | CT brightness along a path; shared by the standard repair and the agent so the rules can't drift apart |
| `conductor/core/anatomy.py` | Reads TotalSegmentator label maps: what tissue a spot lies in, where an artery should be |
| `conductor/core/centerline_tree.py` | Centerline tree with radii, *measured* / *bridged* tags, ends tagged at possible blockages |
| `conductor/core/surface.py` | Closed surface, flat named ends, necks reported; STL per face |
| `conductor/agent/` | The tool layer (`session.py`), the scripted agent and the model-driven agent |
| `conductor/benchmark/` | Breaks clean masks on purpose with an answer key, and scores every route against it |
| `conductor/pipeline.py`, `profiles/*.toml` | Stages in a fixed order with a gate after each; every threshold lives in a profile |

## Data policy

This repository uses **public data only**. No patient images, labels, IDs or dates are ever committed, and no
case data is sent to a cloud model. The git hook in `.githooks/pre-commit` blocks commits that look like they
contain them; turn it on once per clone with `git config core.hooksPath .githooks`.

## References

- Wasserthal et al., *TotalSegmentator*, Radiology: AI 2023.
- Isensee et al., *nnU-Net*, Nature Methods 2021.
- Shit et al., *clDice: a novel topology-preserving loss function for tubular structure segmentation*, CVPR 2021.

## License

[Apache-2.0](LICENSE)
