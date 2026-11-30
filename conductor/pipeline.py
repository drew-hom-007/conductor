"""The fixed workflow: stages in order, a gate after each, the agent only where a gate sends it.

    case -> QC -> repair (standard, or the agent for unsure findings) -> ...later stages...

Every stage returns a StageResult with one status:
  "pass"   : the gate is met, go on;
  "refuse" : stop here, with reasons (e.g. a possible occlusion, or something left for a person).
A stage that needs judgment calls the agent itself (the repair stage does, for unsure findings); the
agent's moves are re-checked by QC inside the CaseSession, so the critic is code, not another model.

Stages so far: QCStage, RepairStage. Scan check, segmentation, centerlines, mesh and measurement are
the next ones (see DESIGN.md); each plugs in the same way.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from conductor.agent.session import CaseSession
from conductor.audit import AuditLog
from conductor.core.anatomy import AnatomyMap
from conductor.core.qc import QCReport, check_mask
from conductor.core.repair import repair_and_verify
from conductor.profile import Profile, load_profile

PASS, REFUSE = "pass", "refuse"


@dataclass
class Case:
    case_id: str
    mask: np.ndarray
    spacing: tuple
    affine: np.ndarray | None = None
    ct: np.ndarray | None = None
    anatomy: AnatomyMap | None = None


@dataclass
class StageResult:
    stage: str
    status: str  # PASS | REFUSE
    reasons: list[str] = field(default_factory=list)  # why it refused (empty on pass)
    warnings: list[str] = field(default_factory=list)  # what to look at even on a pass
    outputs: dict = field(default_factory=dict)  # numbers for the log and the report
    seconds: float = 0.0


@dataclass
class Context:
    """What the stages share for one case."""
    case: Case
    profile: Profile
    audit: AuditLog
    qc_report: QCReport | None = None
    mask: np.ndarray | None = None  # the current, accepted mask (starts as the input)
    record: dict = field(default_factory=dict)  # the repair record written next to the output
    decision: str = ""  # "standard" | "repaired" | "needs_person" | "possible_occlusion"

    @property
    def use_anatomy(self) -> bool:
        return self.case.anatomy is not None

    @property
    def qc_options(self) -> dict:
        return self.profile.qc_options(self.use_anatomy)


class Stage(Protocol):
    name: str

    def run(self, ctx: Context) -> StageResult: ...


class QCStage:
    """Find what is wrong with the mask. Never refuses: findings are for the repair stage."""

    name = "qc"

    def __init__(self, precomputed: QCReport | None = None):
        self.precomputed = precomputed  # reuse a stored QC run (the benchmark scripts do)

    def run(self, ctx: Context) -> StageResult:
        c = ctx.case
        report = self.precomputed or check_mask(c.mask, c.spacing, image=c.ct, affine=c.affine,
                                                anatomy=c.anatomy, **ctx.qc_options)
        ctx.qc_report = report
        warnings = [f"unsure {f.kind}: {d}" for f in report.findings for d in f.doubts]
        return StageResult(self.name, PASS, warnings=warnings,
                           outputs={"pieces": report.n_pieces, "findings": len(report.findings),
                                    "unsure": sum(not f.sure for f in report.findings),
                                    "kinds": [f.kind for f in report.findings]})


AgentFn = Callable[[CaseSession], dict | None]


class RepairStage:
    """Repair every finding. Sure findings: the standard repairs. Any unsure finding: the agent.

    Gate: pass when the result is a checked repair; refuse when the case goes to a person or a
    clinician, or when QC still finds something after the standard repair.
    """

    name = "repair"

    def __init__(self, agent: AgentFn | None = None, agent_name: str = "scripted", sure_only: bool = False):
        self.agent, self.agent_name, self.sure_only = agent, agent_name, sure_only

    def run(self, ctx: Context) -> StageResult:
        c, findings = ctx.case, ctx.qc_report.findings
        if self.agent is None or all(f.sure for f in findings):
            return self._standard(ctx, findings)
        return self._with_agent(ctx, findings)

    def _standard(self, ctx, findings):
        c = ctx.case
        repaired, log = repair_and_verify(c.mask, c.spacing, findings, image=c.ct, affine=c.affine,
                                          anatomy=c.anatomy, sure_only=self.sure_only, **ctx.qc_options)
        ctx.mask, ctx.decision = repaired, "standard"
        ctx.record = {"route": "standard", "actions": log.actions, "after": log.after.to_dict()}
        left = [f.kind for f in log.after.findings]
        queued = [a["done"] for a in log.actions if "queued" in a["done"]]
        reasons = ([f"after the standard repair QC still finds: {', '.join(left)}"] if left else []) + queued
        return StageResult(self.name, REFUSE if reasons else PASS, reasons=reasons,
                           outputs={"route": "standard", "actions": len(log.actions),
                                    "voxels_added": log.voxels_added, "voxels_removed": log.voxels_removed})

    def _with_agent(self, ctx, findings):
        c = ctx.case
        ctx.audit.write("agent_start", agent=self.agent_name, findings=len(findings),
                        unsure=sum(not f.sure for f in findings))
        session = CaseSession(c.mask, c.spacing, findings, image=c.ct, affine=c.affine, anatomy=c.anatomy,
                              qc_options=ctx.qc_options, dark_fraction=ctx.profile.qc.get("dark_fraction", 0.5),
                              listener=lambda e: ctx.audit.write("tool_call", **e), **ctx.profile.agent)
        usage = self.agent(session) or {}
        r = session.result()
        ctx.mask, ctx.decision = r.draft, r.decision
        ctx.record = {"route": f"agent_{self.agent_name}", "decision": r.decision, "summary": r.summary,
                      "facts": session.facts(), "actions": r.actions, "log": r.log,
                      "counts": {"calls": r.calls, "errors": r.errors, "rollbacks": r.rollbacks,
                                 "seconds": r.seconds},
                      "model_usage": usage}
        ctx.audit.write("agent_end", decision=r.decision, facts=session.facts(), model_summary=r.summary,
                        calls=r.calls, errors=r.errors, model_usage=usage)
        reasons = {"needs_person": ["left for a person: the evidence is not clear"],
                   "possible_occlusion": ["possible occlusion: a clinician should look"]}.get(r.decision, [])
        return StageResult(self.name, REFUSE if reasons else PASS, reasons=reasons,
                           outputs={"route": "agent", "decision": r.decision, "calls": r.calls,
                                    "errors": r.errors, "rollbacks": r.rollbacks, "usage": usage})


@dataclass
class PipelineResult:
    case_id: str
    status: str  # PASS if every stage passed, else REFUSE
    stages: list[StageResult]
    mask: np.ndarray
    record: dict
    decision: str
    qc_report: QCReport | None = None

    @property
    def reasons(self) -> list[str]:
        return [r for s in self.stages for r in s.reasons]


class Pipeline:
    def __init__(self, stages: list[Stage], profile: Profile | None = None):
        self.stages = stages
        self.profile = profile or load_profile()

    def run(self, case: Case, audit: AuditLog | None = None) -> PipelineResult:
        audit = audit or AuditLog(None, case.case_id)
        ctx = Context(case=case, profile=self.profile, audit=audit, mask=np.asarray(case.mask) > 0)
        audit.write("pipeline", profile=self.profile.record(), stages=[s.name for s in self.stages],
                    anatomy=ctx.use_anatomy, ct=case.ct is not None)
        results = []
        for stage in self.stages:
            t0 = time.time()
            audit.write("stage_start", stage=stage.name)
            r = stage.run(ctx)
            r.seconds = round(time.time() - t0, 2)
            results.append(r)
            audit.write("stage_end", stage=r.stage, status=r.status, reasons=r.reasons, warnings=r.warnings,
                        outputs=r.outputs, seconds=r.seconds)
            if r.status == REFUSE:
                break
        status = PASS if all(r.status == PASS for r in results) and len(results) == len(self.stages) else REFUSE
        audit.write("end", status=status, decision=ctx.decision, reasons=[x for r in results for x in r.reasons])
        return PipelineResult(case.case_id, status, results, ctx.mask, ctx.record, ctx.decision, ctx.qc_report)
