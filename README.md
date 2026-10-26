# conductor

**Find, explain, repair and learn from vessel segmentation failures in CT.**

Segmentation models (nnU-Net, TotalSegmentator) can score a high Dice and still break a vessel into pieces.
A broken vessel can't be measured or simulated. `conductor` is a fixed workflow plus one AI agent that steps in
when quality control fails: it diagnoses the break, proposes a repair, checks the repair, and queues it for a
human to approve.

> Status: early work in progress. Step 1 of the build: core metrics.

## What's here so far

| Module | What it measures | Why |
|---|---|---|
| `conductor.core.connectivity` | How many separate pieces a mask has (6- or 26-connectivity) | A vessel tree should be one piece; extra pieces mean breaks or stray blobs |
| `conductor.core.cldice` | Dice and clDice (centerline Dice) | Dice barely notices a small gap; clDice and piece counts do |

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
