"""QC, repair and agent runs over every case of a benchmark. Each writes into a run folder:

    <bench>/runs/<run>/config.json, <case>.json            run_qc: one QC report per case
    <bench>/runs/<run>/repaired[_sure_only]/<case>.*         run_repair
    <bench>/runs/<run>/repaired_agent_<name>/<case>.*        run_agent (+ audit/<case>.jsonl, agent_summary.json)

run_repair and run_agent reuse the stored QC reports, so the same findings go to every repair method.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from conductor.audit import AuditLog
from conductor.core.qc import QCReport
from conductor.io import save_nifti
from conductor.core.centerline_tree import write_vtp
from conductor.core.surface import write_surface
from conductor.pipeline import CenterlineStage, MeshStage, Pipeline, QCStage, RepairStage
from conductor.profile import Profile, load_profile
from conductor.workflow import case_folders, load_case


def run_qc(bench: Path, run: str, use_anatomy: bool, profile: Profile | None = None) -> None:
    profile = profile or load_profile()
    out = Path(bench) / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    opts = profile.qc_options(use_anatomy)
    config = {"anatomy": use_anatomy, "expected_arteries": opts["expected_arteries"],
              "paired_top_branches": opts["paired_top_branches"], "profile": profile.record()}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    cases = case_folders(bench)
    t0 = time.time()
    for folder in cases:
        result = Pipeline([QCStage()], profile).run(load_case(folder, use_anatomy))
        (out / f"{result.case_id}.json").write_text(json.dumps(result.qc_report.to_dict(), indent=2))
        kinds = ", ".join(result.stages[0].outputs["kinds"]) or "no findings"
        print(f"{result.case_id}: {result.qc_report.n_pieces} piece(s); {kinds}", flush=True)
    print(f"\n{len(cases)} cases checked in {time.time() - t0:.0f} s -> {out}")


def _run_config(run_dir: Path) -> tuple[dict, Profile]:
    """The QC run's settings, and its profile (runs made before profiles existed used the CCA one)."""
    config = json.loads((run_dir / "config.json").read_text())
    profile = load_profile(config.get("profile", {}).get("name", "carotid_cca"))
    return config, profile


def run_repair(bench: Path, run: str, sure_only: bool = False) -> None:
    """Repair every case from its stored QC findings with the standard repairs, then re-check it."""
    run_dir = Path(bench) / "runs" / run
    config, profile = _run_config(run_dir)
    out = run_dir / ("repaired_sure_only" if sure_only else "repaired")
    out.mkdir(exist_ok=True)
    for folder in case_folders(bench):
        report = QCReport.from_dict(json.loads((run_dir / f"{folder.name}.json").read_text()))
        case = load_case(folder, config["anatomy"])
        r = Pipeline([QCStage(report), RepairStage(sure_only=sure_only)], profile).run(case)
        save_nifti(r.mask, case.affine, out / f"{r.case_id}.nii.gz")
        (out / f"{r.case_id}.json").write_text(json.dumps(r.record, indent=2, default=str))
        done = "; ".join(a["done"] for a in r.record["actions"]) or "nothing to do"
        left = ", ".join(f["kind"] for f in r.record["after"]["findings"]) or "clean"
        print(f"{r.case_id}: {done} -> after: {left}", flush=True)


def run_agent(bench: Path, run: str, agent_name: str, agent, limit: int | None = None,
              resume: bool = False) -> None:
    """Sure cases get the standard repair; cases with any unsure finding go to the agent.

    resume: skip cases already written by an interrupted run (the summary then counts this run only).
    """
    run_dir = Path(bench) / "runs" / run
    config, profile = _run_config(run_dir)
    out = run_dir / f"repaired_agent_{agent_name}"
    out.mkdir(exist_ok=True)
    totals = {"to_agent": 0, "calls": 0, "errors": 0, "rollbacks": 0, "seconds": 0.0,
              "model_calls": 0, "input_tokens": 0, "output_tokens": 0, "no_tool_turns": 0}
    decisions: dict[str, int] = {}
    t0 = time.time()
    for folder in case_folders(bench):
        if resume and (out / f"{folder.name}.json").exists() and (out / f"{folder.name}.nii.gz").exists():
            continue
        if limit is not None and totals["to_agent"] >= limit:
            break
        report = QCReport.from_dict(json.loads((run_dir / f"{folder.name}.json").read_text()))
        audit = AuditLog(out / "audit" / f"{folder.name}.jsonl", folder.name,
                         header={"qc_run": run, "agent": agent_name})
        case = load_case(folder, config["anatomy"])
        r = Pipeline([QCStage(report), RepairStage(agent, agent_name)], profile).run(case, audit)
        if r.record["route"] != "standard":
            totals["to_agent"] += 1
            for k in ("calls", "errors", "rollbacks", "seconds"):
                totals[k] += r.record["counts"][k]
            for k in ("model_calls", "input_tokens", "output_tokens", "no_tool_turns"):
                totals[k] += r.record["model_usage"].get(k, 0)
        decisions[r.decision] = decisions.get(r.decision, 0) + 1
        save_nifti(r.mask, case.affine, out / f"{r.case_id}.nii.gz")
        (out / f"{r.case_id}.json").write_text(json.dumps(r.record, indent=2, default=str))
        print(f"{r.case_id}: {r.decision}", flush=True)
    totals["seconds"] = round(totals["seconds"], 1)
    summary = {"agent": agent_name, "decisions": decisions, **totals, "wall_seconds": round(time.time() - t0, 1),
               "profile": profile.record()}
    name = "agent_summary_resume.json" if resume else "agent_summary.json"  # keep a full run's summary
    (out / name).write_text(json.dumps(summary, indent=2))
    print(f"\n{summary}")


def run_case(folder: Path, out: Path, use_anatomy: bool, agent=None, agent_name: str = "scripted",
             profile: Profile | None = None):
    """The whole pipeline on one case folder, from QC on: writes repaired.nii.gz, centerlines.json/.vtp,
    the CFD surface (surface/: surface.stl, one STL per named face, surface.vtp, surface_mesh.json),
    record.json and audit.jsonl."""
    profile = profile or load_profile()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    audit = AuditLog(out / "audit.jsonl", Path(folder).name, header={"agent": agent_name if agent else None})
    case = load_case(folder, use_anatomy)
    r = Pipeline([QCStage(), RepairStage(agent, agent_name), CenterlineStage(), MeshStage()], profile).run(case, audit)
    save_nifti(r.mask, case.affine, out / "repaired.nii.gz")
    if r.tree is not None:
        (out / "centerlines.json").write_text(json.dumps(r.tree.to_dict(), default=str))
        write_vtp(r.tree, out / "centerlines.vtp")
    if r.surface is not None:
        write_surface(r.surface, out / "surface" / "surface")
    (out / "record.json").write_text(json.dumps({"status": r.status, "decision": r.decision, "reasons": r.reasons,
                                                 "qc": r.qc_report.to_dict(), **r.record}, indent=2, default=str))
    return r

