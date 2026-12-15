"""One command for everything:

    conductor qc     <bench> <run> [--anatomy] [--profile carotid_cca]
    conductor repair <bench> <run> [--sure-only]
    conductor agent  <bench> <run> [--agent scripted | --model [inkling-2-mini] [--base-url URL]] [--limit N] [--resume]
    conductor score  <bench> <run>
    conductor centerlines <bench> <run> [--repaired repaired_agent_scripted]
    conductor mesh   <bench> <run> [--repaired repaired_agent_scripted] [--region common_carotid_artery_right]
    conductor case   <case dir> <out dir> [--anatomy] [--profile ...] [--agent ... | --model ...]
    conductor profiles

`case` runs the whole pipeline on one case folder (mask.nii.gz, ct.nii.gz, optional anatomy/) and writes
repaired.nii.gz, centerlines.json, centerlines.vtp, surface/ (CFD STLs), record.json and audit.jsonl. Models run locally through Ollama by default
(--base-url http://localhost:11434), and only approved ones (conductor.agent.model.APPROVED_LOCAL_MODELS).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _agent(args):
    """(name, agent function) from --agent / --model, or (name, None) for standard repairs only."""
    if getattr(args, "model", None):
        from conductor.agent.model import OLLAMA_URL, check_local_model, make_client, model_agent

        base = args.base_url or OLLAMA_URL
        if base != "claude" and (why := check_local_model(args.model)):
            sys.exit(why)
        client = make_client(None if base == "claude" else base)
        name = args.model.replace(":", "-").replace("/", "-")
        return name, (lambda s: model_agent(s, client, args.model))
    from conductor.agent import scripted_agent

    agents = {"scripted": scripted_agent}
    name = getattr(args, "agent", None) or "scripted"
    if name not in agents:
        sys.exit(f"unknown agent {name!r}; agents: {', '.join(agents)}, or --model <ollama model>")
    return name, agents[name]


def _add_agent_options(p):
    g = p.add_mutually_exclusive_group()
    g.add_argument("--agent", help="a built-in agent (scripted)")
    g.add_argument("--model", nargs="?", const="inkling-2-mini",
                   help="a tool-using model (default inkling-2-mini; local Ollama, approved models only)")
    p.add_argument("--base-url", help="model server (default: local Ollama)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="conductor", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("qc", help="QC every case of a benchmark (never reads the answer keys)")
    p.add_argument("bench", type=Path)
    p.add_argument("run")
    p.add_argument("--anatomy", action="store_true", help="use each case's anatomy/ label maps")
    p.add_argument("--profile", default="carotid_cca", help="built-in profile name or a .toml path")

    p = sub.add_parser("repair", help="standard repairs from a QC run's findings")
    p.add_argument("bench", type=Path)
    p.add_argument("run")
    p.add_argument("--sure-only", action="store_true", help="queue unsure findings instead of repairing them")

    p = sub.add_parser("agent", help="unsure cases to an agent, the rest the standard way")
    p.add_argument("bench", type=Path)
    p.add_argument("run")
    _add_agent_options(p)
    p.add_argument("--limit", type=int, help="stop after N cases have gone to the agent")
    p.add_argument("--resume", action="store_true", help="skip cases an interrupted run already wrote")

    p = sub.add_parser("score", help="score a run against the answer keys")
    p.add_argument("bench", type=Path)
    p.add_argument("run")

    p = sub.add_parser("centerlines", help="centerline trees of a run's repaired cases, scored")
    p.add_argument("bench", type=Path)
    p.add_argument("run")
    p.add_argument("--repaired", default="repaired", help="which repair folder (e.g. repaired_agent_scripted)")

    p = sub.add_parser("mesh", help="CFD surfaces (STL, named faces) of a run's repaired cases, checked and scored")
    p.add_argument("bench", type=Path)
    p.add_argument("run")
    p.add_argument("--repaired", default="repaired", help="which repair folder (e.g. repaired_agent_scripted)")
    p.add_argument("--limit", type=int, help="only the first N cases")
    p.add_argument("--region", help="comma-separated anatomy-map arteries to mesh (default: the whole tree)")

    p = sub.add_parser("case", help="the whole pipeline on one case folder")
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--anatomy", action="store_true")
    p.add_argument("--profile", default="carotid_cca")
    _add_agent_options(p)

    sub.add_parser("profiles", help="list the built-in anatomy profiles")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    from conductor.profile import builtin_profiles, load_profile

    if args.command == "profiles":
        for name in builtin_profiles():
            p = load_profile(name)
            print(f"{name:16} {p.description}")
        return

    from conductor.workflow import runs
    from conductor.workflow.score import score_run

    if args.command == "qc":
        runs.run_qc(args.bench, args.run, args.anatomy, load_profile(args.profile))
    elif args.command == "repair":
        runs.run_repair(args.bench, args.run, args.sure_only)
    elif args.command == "agent":
        name, agent = _agent(args)
        runs.run_agent(args.bench, args.run, name, agent, args.limit, args.resume)
    elif args.command == "score":
        score_run(args.bench, args.run)
    elif args.command == "centerlines":
        from conductor.workflow.centerlines import run_centerlines

        run_centerlines(args.bench, args.run, args.repaired)
    elif args.command == "mesh":
        from conductor.workflow.mesh import run_mesh

        run_mesh(args.bench, args.run, args.repaired, args.limit, args.region.split(",") if args.region else None)
    elif args.command == "case":
        name, agent = _agent(args) if (args.agent or args.model) else ("none", None)
        r = runs.run_case(args.folder, args.out, args.anatomy, agent, name, load_profile(args.profile))
        print(f"{r.case_id}: {r.status} ({r.decision})" + (": " + "; ".join(r.reasons) if r.reasons else ""))
        print(f"-> {args.out}/repaired.nii.gz, centerlines.json, centerlines.vtp, surface/, record.json, audit.jsonl")


if __name__ == "__main__":
    main()
