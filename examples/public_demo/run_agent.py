"""Hand the unsure cases of a QC run to an agent; repair the sure cases the standard way.

Usage:
    python examples/public_demo/run_agent.py <benchmark dir> <qc run name> [--agent scripted]
    python examples/public_demo/run_agent.py <benchmark dir> <qc run name> --model qwen3:8b [--limit N]

--model runs a tool-using model through the Anthropic SDK, by default on a local Ollama server
(--base-url, default http://localhost:11434; --base-url claude uses Claude with ANTHROPIC_API_KEY).
--limit N stops after N cases have gone to the agent (for a quick try).
--resume skips cases that already have an output from an earlier, interrupted run (the summary then
counts only the cases run this time).

Cases where every finding is sure go through the standard repair. Cases with any unsure finding get a
CaseSession (tools, draft, checks, log) and the agent drives it. Reads only cases/ and the QC run.

Writes <benchmark dir>/runs/<run>/repaired_agent_<name>/<case>.nii.gz and <case>.json (actions,
decision, summary, call log, counts). Score it with score_run.py <bench> <run>.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from conductor.agent import CaseSession, scripted_agent
from conductor.agent.model import OLLAMA_URL, make_client, model_agent
from conductor.core.anatomy import AnatomyMap
from conductor.core.qc import QCReport
from conductor.core.repair import repair_and_verify
from conductor.io import load_nifti, save_nifti

AGENTS = {"scripted": scripted_agent}


def main(bench: Path, run: str, agent_name: str, agent=None, limit: int | None = None,
         resume: bool = False) -> None:
    agent = agent or AGENTS[agent_name]
    run_dir = bench / "runs" / run
    config = json.loads((run_dir / "config.json").read_text())
    qc_options = {"expected_arteries": config["expected_arteries"],
                  "paired_top_branches": config["paired_top_branches"]}
    out = run_dir / f"repaired_agent_{agent_name}"
    out.mkdir(exist_ok=True)
    totals = {"to_agent": 0, "calls": 0, "errors": 0, "rollbacks": 0, "seconds": 0.0,
              "model_calls": 0, "input_tokens": 0, "output_tokens": 0, "no_tool_turns": 0}
    decisions = {}
    t0 = time.time()
    for case in sorted(p for p in (bench / "cases").iterdir() if p.is_dir()):
        if resume and (out / f"{case.name}.json").exists() and (out / f"{case.name}.nii.gz").exists():
            continue
        report =QCReport.from_dict(json.loads((run_dir / f"{case.name}.json").read_text()))
        if limit is not None and totals["to_agent"] >= limit:
            break
        mask, ct = load_nifti(case / "mask.nii.gz"), load_nifti(case / "ct.nii.gz")
        anatomy = AnatomyMap.load(case / "anatomy") if config["anatomy"] else None
        if all(f.sure for f in report.findings):
            repaired, log = repair_and_verify(mask.data, mask.spacing, report.findings, image=ct.data,
                                              affine=mask.affine, anatomy=anatomy, **qc_options)
            record = {"route": "standard", "actions": log.actions}
            decision = "standard"
        else:
            session = CaseSession(mask.data, mask.spacing, report.findings, image=ct.data, affine=mask.affine,
                                  anatomy=anatomy, qc_options=qc_options)
            usage = agent(session) or {}
            r = session.result()
            repaired, decision = r.draft, r.decision
            record = {"route": f"agent_{agent_name}", "decision": r.decision, "summary": r.summary,
                      "actions": r.actions, "log": r.log,
                      "counts": {"calls": r.calls, "errors": r.errors, "rollbacks": r.rollbacks, "seconds": r.seconds},
                      "model_usage": usage}
            totals["to_agent"] += 1
            for k in ("calls", "errors", "rollbacks", "seconds"):
                totals[k] += getattr(r, k)
            for k in ("model_calls", "input_tokens", "output_tokens", "no_tool_turns"):
                totals[k] += usage.get(k, 0)
        decisions[decision] = decisions.get(decision, 0) + 1
        save_nifti(repaired, mask.affine, out / f"{case.name}.nii.gz")
        (out / f"{case.name}.json").write_text(json.dumps(record, indent=2, default=str))
        print(f"{case.name}: {decision}", flush=True)
    totals["seconds"] = round(totals["seconds"], 1)
    summary = {"agent": agent_name, "decisions": decisions, **totals, "wall_seconds": round(time.time() - t0, 1)}
    name = "agent_summary_resume.json" if resume else "agent_summary.json"  # don't overwrite a full run's summary
    (out / name).write_text(json.dumps(summary, indent=2))
    print(f"\n{summary}")


def _option(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


if __name__ == "__main__":
    values = {_option(o) for o in ("--agent", "--model", "--base-url", "--limit")}
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in values]
    limit = int(_option("--limit")) if _option("--limit") else None
    resume = "--resume" in sys.argv
    if len(args) != 2:
        sys.exit(__doc__)
    if _option("--model"):
        model = _option("--model")
        base = _option("--base-url", OLLAMA_URL)
        client = make_client(None if base == "claude" else base)
        name = model.replace(":", "-").replace("/", "-")
        main(Path(args[0]), args[1], name, lambda s: model_agent(s, client, model), limit, resume)
    else:
        name = _option("--agent", "scripted")
        if name not in AGENTS:
            sys.exit(__doc__)
        main(Path(args[0]), args[1], name, limit=limit, resume=resume)
