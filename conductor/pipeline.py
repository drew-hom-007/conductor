"""The fixed workflow: stages in order, a gate after each, the agent only where a gate sends it.

    case -> QC -> repair (standard, or the agent for unsure findings) -> centerline tree -> CFD surface -> ...

Every stage returns a StageResult with one status:
  "pass"    : the gate is met, go on;
  "partial" : go on, but the result has a stated limit (e.g. a possible occlusion is left open: the
              centerline tree stops there, tagged, and nothing later may assume flow through it);
  "refuse"  : stop here, with reasons (e.g. something left for a person).
A stage that needs judgment calls the agent itself (the repair stage does, for unsure findings); the
agent's moves are re-checked by QC inside the CaseSession, so the critic is code, not another model.

Stages so far: QCStage, RepairStage, CenterlineStage, MeshStage (the CFD surface). Scan check,
segmentation, the volume mesh and measurement are the next ones (see DESIGN.md); each plugs in the same way.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from conductor.agent.session import CaseSession
from conductor.audit import AuditLog
from conductor.core.anatomy import AnatomyMap
from conductor.core.centerline_tree import OCCLUSION_END, CenterlineTree, extract_tree
from conductor.core.qc import QCReport, check_mask
from conductor.core.repair import repair_and_verify
from conductor.core.surface import CLOSED_END, Surface, build_surface, region_mask
from conductor.profile import Profile, load_profile

PASS, PARTIAL, REFUSE = "pass", "partial", "refuse"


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
    status: str  # PASS | PARTIAL | REFUSE
    reasons: list[str] = field(default_factory=list)  # why it refused or is partial (empty on pass)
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
    tree: CenterlineTree | None = None
    surface: Surface | None = None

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
        if left and not queued and set(left) == {"occlusion"}:  # only a possible occlusion is left: go on
            return StageResult(self.name, PARTIAL, reasons=["possible occlusion left open: a clinician should look"],
                               outputs={"route": "standard", "actions": len(log.actions),
                                        "voxels_added": log.voxels_added, "voxels_removed": log.voxels_removed})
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
        status, reasons = {"needs_person": (REFUSE, ["left for a person: the evidence is not clear"]),
                           "possible_occlusion": (PARTIAL, ["possible occlusion left open: a clinician should look"])
                           }.get(r.decision, (PASS, []))
        return StageResult(self.name, status, reasons=reasons,
                           outputs={"route": "agent", "decision": r.decision, "calls": r.calls,
                                    "errors": r.errors, "rollbacks": r.rollbacks, "usage": usage})


class CenterlineStage:
    """Centerline tree of the accepted mask, with a radius per point and where each stretch came from.

    Gate: refuse when there is no tree, or it falls apart into more pieces than the mask should have (one,
    or more only where a possible occlusion splits it); partial when the tree stops at a possible occlusion
    or an expected artery has no centerline; warnings for sharp radius jumps (a possible false narrowing,
    e.g. a too-thin bridge) and for how much of the tree was bridged.
    """

    name = "centerline"

    def __init__(self, max_radius_jump: float = 2.5):
        self.max_radius_jump = max_radius_jump

    def run(self, ctx: Context) -> StageResult:
        c = ctx.case
        accepted = np.asarray(ctx.mask) > 0
        occ_findings = [f for f in (ctx.qc_report.findings if ctx.qc_report else []) if f.kind == "occlusion"]
        occlusions = [p for f in occ_findings for p in [f.location_vox, *f.evidence.get("tips_vox", [])]]
        tree = extract_tree(accepted, c.spacing, added=accepted & ~(np.asarray(c.mask) > 0),
                            occlusions=occlusions, anatomy=c.anatomy, affine=c.affine)
        ctx.tree = tree
        stops = [n for n in tree.nodes if n.tag == OCCLUSION_END]
        outputs = {"segments": len(tree.segments), "length_mm": round(tree.length_mm, 1),
                   "bridged_mm": round(tree.bridged_mm, 1), "pieces": tree.pieces,
                   "tips": sum(n.kind == "tip" for n in tree.nodes), "stops_at_occlusion": len(stops)}
        if not tree.segments:
            return StageResult(self.name, REFUSE, reasons=["no centerline: the mask is empty"], outputs=outputs)
        allowed = 1 + len(occ_findings)
        if tree.pieces > allowed:
            return StageResult(self.name, REFUSE, outputs=outputs,
                               reasons=[f"the centerline tree is in {tree.pieces} pieces (at most {allowed} "
                                        "expected): the vessel is still broken"])
        warnings = []
        if tree.bridged_mm:
            warnings.append(f"{tree.bridged_mm:.0f} mm of the tree ({tree.bridged_mm / tree.length_mm:.0%}) "
                            "runs through bridged vessel")
        for sgm in tree.segments:
            r = np.asarray(sgm.radius_mm)
            if len(r) > 2 and r.min() > 0 and r.max() / r.min() > self.max_radius_jump:
                warnings.append(f"segment {sgm.id}{' (' + sgm.name + ')' if sgm.name else ''}: radius "
                                f"{r.min():.1f} to {r.max():.1f} mm, a possible false narrowing")
        reasons = [f"possible occlusion left open at {f.location_vox}: the tree stops there" for f in occ_findings]
        if occ_findings and not stops:
            warnings.append("no tree end could be tagged at the possible occlusion")
        if c.anatomy is not None:
            named = {sgm.name for sgm in tree.segments}
            missing = [a for a in ctx.profile.expected_arteries
                       if c.anatomy.structure(a) is not None and a not in named]
            reasons += [f"no centerline in {a}" for a in missing]
        return StageResult(self.name, PARTIAL if reasons else PASS, reasons=reasons, warnings=warnings,
                           outputs=outputs)


class MeshStage:
    """CFD-ready surface (core.surface): one closed surface, flat named ends (inlet, outlets), bridged faces marked.

    Gate: refuse when the surface fails a check (not closed, not one simple tube tree, an open end without
    exactly one flat cap, volume far from the mask's); partial when an end is left closed at a possible
    occlusion or part of the vessel is left out (no flow may be assumed there); warnings for thin necks
    that had to be widened (a thin join, a tight stenosis or a too-thin bridge: a person should look),
    outlets moved back to reach a usable width, short ends, and how much of the wall was bridged.
    """

    name = "mesh"

    def __init__(self, region: list[str] | None = None, **options):
        self.region = list(region) if region else None  # anatomy-map arteries to mesh (default: the whole tree)
        self.options = options  # passed to build_surface (inlet, grid_mm, sigma_mm, cut_mm, ...)

    def run(self, ctx: Context) -> StageResult:
        c = ctx.case
        if ctx.tree is None or not ctx.tree.segments:
            return StageResult(self.name, REFUSE, reasons=["no centerline tree to place the cuts"])
        accepted = np.asarray(ctx.mask) > 0
        added = accepted & ~(np.asarray(c.mask) > 0)
        options = {**ctx.profile.mesh, **self.options}
        tree = ctx.tree
        try:
            if self.region:
                if c.anatomy is None:
                    return StageResult(self.name, REFUSE, reasons=["a region needs an anatomy map"])
                accepted = region_mask(accepted, c.anatomy, self.region)
                stops = [n.vox for n in ctx.tree.nodes if n.tag == OCCLUSION_END]
                tree = extract_tree(accepted, c.spacing, added=added & accepted, occlusions=stops,
                                    anatomy=c.anatomy, affine=c.affine)
            surf = build_surface(accepted, c.spacing, tree, affine=c.affine, added=added & accepted, **options)
        except ValueError as e:
            return StageResult(self.name, REFUSE, reasons=[str(e)])
        ctx.surface = surf
        k = surf.checks
        outputs = {key: k[key] for key in ("closed", "loops", "triangles", "surface_ml", "vol_vs_mask", "open_ends",
                                           "closed_ends", "left_out_ends", "neck_mm", "bridged_area_share")}
        if self.region:
            outputs["region"] = self.region
        outputs["zones"] = {z: next((e.cap_d_mm for e in surf.ends if e.zone == z), None)
                            for z in surf.zones().values() if z != "wall"}
        if k["problems"]:
            return StageResult(self.name, REFUSE, reasons=[f"surface check: {p}" for p in k["problems"]],
                               outputs=outputs)
        reasons = [f"{e.artery or 'vessel'} end left closed at a possible occlusion (no outlet there)"
                   for e in surf.ends if e.kind == CLOSED_END]
        if k["left_out_ml"] > 0:
            reasons.append(f"{k['left_out_ml'] * 1000:.0f} mm3 of vessel not joined to the main tree left out "
                           f"({k['left_out_ends']} ends)")
        warnings = []
        if k["neck_mm"]:
            warnings.append(f"{k['neck_mm']} mm of path widened to {surf.settings['neck_radius_mm']} mm radius "
                            "(thin join, tight stenosis or a too-thin bridge?)")
        for e in surf.ends:
            if e.moved_back_mm:
                warnings.append(f"{e.zone}: cut moved back {e.moved_back_mm} mm to reach a usable width")
            if e.short:
                warnings.append(f"{e.zone}: the end's segment is short, cut nearer the tip than usual")
        if k["dropped_ml"] > 0.01:
            warnings.append(f"{k['dropped_ml'] * 1000:.0f} mm3 of surface fell off at the cuts and was left out")
        if k["bridged_area_share"]:
            warnings.append(f"{k['bridged_area_share']:.0%} of the wall lies in bridged vessel")
        return StageResult(self.name, PARTIAL if reasons else PASS, reasons=reasons, warnings=warnings,
                           outputs=outputs)


@dataclass
class PipelineResult:
    case_id: str
    status: str  # REFUSE if a stage refused, PARTIAL if any was partial, else PASS
    stages: list[StageResult]
    mask: np.ndarray
    record: dict
    decision: str
    qc_report: QCReport | None = None
    tree: CenterlineTree | None = None
    surface: Surface | None = None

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
        if any(r.status == REFUSE for r in results) or len(results) < len(self.stages):
            status = REFUSE
        else:
            status = PARTIAL if any(r.status == PARTIAL for r in results) else PASS
        audit.write("end", status=status, decision=ctx.decision, reasons=[x for r in results for x in r.reasons])
        return PipelineResult(case.case_id, status, results, ctx.mask, ctx.record, ctx.decision, ctx.qc_report,
                              ctx.tree, ctx.surface)
