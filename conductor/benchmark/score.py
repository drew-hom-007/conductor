"""Score QC findings against a benchmark answer key.

Each fault in the key ends up as one of:
    found         a finding of the same kind close enough to it
    misdiagnosed  a finding close enough, but of another kind (e.g. an occlusion called a gap)
    missed        nothing close enough
Findings that match no fault are false alarms.

"Close enough" depends on the fault: gaps/occlusions within 10 mm + half their length, stray pieces
within 10 mm, missing branches within 50 mm of the missing branch's centerline (only its rough
position can be guessed). A finding without a location can only match a fault of the same kind.

The most dangerous mistakes are counted separately: calling an occlusion a gap (acting on it would
bridge a really blocked artery, i.e. invent a vessel) and calling a stray piece a gap (acting on it
would join an unrelated structure, e.g. a vein, to the artery). Calling a break (gap or occlusion) a
stray piece is counted too: acting on it would delete a cut-off piece of real artery.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from conductor.benchmark.case import AnswerKey
from conductor.core.cldice import cldice, dice
from conductor.core.connectivity import count_pieces
from conductor.core.qc import Finding
from conductor.core.topology import betti0, ccdice

BASE_TOLERANCE_MM = {"gap": 10.0, "occlusion": 10.0, "stray_piece": 10.0, "missing_branch": 50.0,
                     "truncated_branch": 50.0}
# A fault counts as found by a finding of these kinds (QC calls a cut-short branch a missing branch).
FOUND_BY = {"truncated_branch": {"missing_branch"}}


def _same(fault_kind: str, finding_kind: str) -> bool:
    return finding_kind == fault_kind or finding_kind in FOUND_BY.get(fault_kind, set())


@dataclass
class CaseScore:
    case_id: str
    outcomes: list[dict] = field(default_factory=list)  # one per fault
    false_alarms: list[dict] = field(default_factory=list)  # unmatched findings

    @property
    def dangerous(self) -> int:
        return sum(o["fault"] in ("occlusion", "stray_piece") and o["finding"] == "gap"
                   for o in self.outcomes)

    @property
    def dangerous_deletions(self) -> int:
        return sum(o["fault"] in ("gap", "occlusion") and o["finding"] == "stray_piece"
                   for o in self.outcomes)


def tolerance_mm(fault) -> float:
    tol = BASE_TOLERANCE_MM.get(fault.kind, 10.0)
    if fault.kind in ("gap", "occlusion"):
        tol += fault.size_mm / 2
    return tol


def score_case(key: AnswerKey, findings: list[Finding]) -> CaseScore:
    sp = np.asarray(key.spacing, float)
    faults = [f for f in key.faults if f.kind != "side_swap"]
    candidates = []  # (wrong kind?, distance, fault index, finding index)
    for i, fault in enumerate(faults):
        for j, finding in enumerate(findings):
            same = _same(fault.kind, finding.kind)
            if finding.location_vox is None:
                if same:
                    candidates.append((0, float("inf"), i, j))
                continue
            d = _distance_mm(finding.location_vox, fault, sp)
            if d <= tolerance_mm(fault):
                candidates.append((0 if same else 1, d, i, j))

    used_faults, used_findings = {}, set()
    for wrong, d, i, j in sorted(candidates):
        if i in used_faults or j in used_findings:
            continue
        used_faults[i] = (j, d)
        used_findings.add(j)

    score = CaseScore(key.case_id)
    for i, fault in enumerate(faults):
        if i in used_faults:
            j, d = used_faults[i]
            kind = findings[j].kind
            outcome = "found" if _same(fault.kind, kind) else "misdiagnosed"
            score.outcomes.append({"fault": fault.kind, "finding": kind, "outcome": outcome,
                                   "distance_mm": None if np.isinf(d) else round(d, 1), "finding_index": j})
        else:
            score.outcomes.append({"fault": fault.kind, "finding": None, "outcome": "missed",
                                   "distance_mm": None, "finding_index": None})
    for j, finding in enumerate(findings):
        if j not in used_findings:
            score.false_alarms.append({"finding": finding.kind, "location_vox": finding.location_vox,
                                       "finding_index": j})
    return score


def repair_metrics(repaired, broken, reference, key: AnswerKey) -> dict:
    """How good a repair is, compared with the clean reference.

    The target is the reference minus any occluded segment: a really blocked artery should stay out
    of the mask, so filling it is counted as an error ("filled_occlusion_mm3"), not a success.
    Additions more than one voxel outside the reference count as wrong additions (e.g. a bridge into
    a vein). True vessel that was in the broken mask and is gone after the repair counts as deleted
    (e.g. keeping only the largest piece throws away the vessel past a gap).
    """
    repaired, broken, reference = (np.asarray(x) > 0 for x in (repaired, broken, reference))
    vox = float(np.prod(key.spacing))
    removed, _ = ndimage.label(reference & ~broken)
    occluded = np.zeros_like(reference)
    for f in key.faults:
        if f.kind == "occlusion" and removed[f.center_vox]:
            occluded |= removed == removed[f.center_vox]
    target = reference & ~occluded
    lost = np.zeros_like(reference)  # removed branches (missing or cut short): were they added back?
    for f in key.faults:
        if f.kind in ("missing_branch", "truncated_branch") and removed[f.center_vox]:
            lost |= removed == removed[f.center_vox]
    before, after = cldice(broken, target), cldice(repaired, target)
    near_reference = ndimage.binary_dilation(reference, iterations=1)
    return {
        "dice_before": round(dice(broken, target), 4), "dice_after": round(dice(repaired, target), 4),
        "cldice_before": round(before.cldice, 4), "cldice_after": round(after.cldice, 4),
        "pieces_before": count_pieces(broken), "pieces_after": count_pieces(repaired),
        "pieces_target": count_pieces(target),
        # Literature scores (26-connectivity), for comparison with other repair methods.
        "ccdice_before": round(ccdice(broken, target), 4), "ccdice_after": round(ccdice(repaired, target), 4),
        "betti0_before": betti0(broken), "betti0_after": betti0(repaired), "betti0_target": betti0(target),
        "wrong_additions_mm3": round(float((repaired & ~broken & ~near_reference).sum() * vox), 1),
        "filled_occlusion_mm3": round(float((repaired & occluded).sum() * vox), 1),
        "deleted_vessel_mm3": round(float((target & broken & ~repaired).sum() * vox), 1),
        "branch_recovered": round(float((repaired & lost).sum() / lost.sum()), 3) if lost.any() else None,
    }


def _distance_mm(location, fault, sp) -> float:
    """Distance from a finding to a fault; for a missing branch, to the nearest point of its centerline line."""
    p = np.asarray(location, float) * sp
    ends = fault.details.get("ends_vox") if fault.kind in ("missing_branch", "truncated_branch") else None
    if not ends:
        return float(np.linalg.norm(p - np.asarray(fault.center_vox, float) * sp))
    a, b = (np.asarray(e, float) * sp for e in ends)
    t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0.0, 1.0)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def summarize(scores: list[CaseScore]) -> dict:
    """Totals per fault kind plus case-level numbers."""
    by_kind: dict[str, dict] = {}
    for s in scores:
        for o in s.outcomes:
            k = by_kind.setdefault(o["fault"], {"n": 0, "found": 0, "misdiagnosed": 0, "missed": 0,
                                                "distances": []})
            k["n"] += 1
            k[o["outcome"]] += 1
            if o["distance_mm"] is not None:
                k["distances"].append(o["distance_mm"])
    for k in by_kind.values():
        dists = k.pop("distances")
        k["mean_location_error_mm"] = round(float(np.mean(dists)), 1) if dists else None

    broken = [s for s in scores if s.outcomes]
    controls = [s for s in scores if not s.outcomes]
    return {
        "by_kind": by_kind,
        "false_alarms": sum(len(s.false_alarms) for s in scores),
        "dangerous_bridges": sum(s.dangerous for s in scores),
        "dangerous_deletions": sum(s.dangerous_deletions for s in scores),
        "broken_cases_flagged": f"{sum(any(o['outcome'] != 'missed' for o in s.outcomes) for s in broken)}/{len(broken)}",
        "controls_with_any_finding": f"{sum(bool(s.false_alarms) for s in controls)}/{len(controls)}",
    }


OUTCOMES = ("right", "left for a person", "gap sent to a clinician", "occlusion not flagged",
            "not fully fixed", "dangerous: occlusion filled", "dangerous: true vessel deleted")


def repair_outcome(metrics: dict, has_occlusion: bool, to_person: bool, to_clinician: bool,
                   max_wrong_mm3: float = 50.0, min_branch_recovered: float = 0.5,
                   max_deleted_mm3: float = 50.0) -> str:
    """The outcome of one repaired case, judged against what the right answer was (one of OUTCOMES).

    Right means: the vessel ends up in the right number of pieces, no more than `max_wrong_mm3` is added
    outside the true vessel, no more than `max_deleted_mm3` of true vessel is deleted, a removed branch is at least `min_branch_recovered` back, no occlusion is
    filled, and the case goes to a clinician exactly when it has an occlusion (and not to a person:
    everything else was settled).
    """
    if metrics["filled_occlusion_mm3"] > 0:
        return "dangerous: occlusion filled"
    if metrics.get("deleted_vessel_mm3", 0.0) > max_deleted_mm3:
        return "dangerous: true vessel deleted"  # a CFD model would lose that stretch of artery
    if to_person:
        return "left for a person"
    if to_clinician and not has_occlusion:
        return "gap sent to a clinician"
    if has_occlusion and not to_clinician:
        return "occlusion not flagged"
    fixed = metrics["pieces_after"] == metrics["pieces_target"] and metrics["wrong_additions_mm3"] <= max_wrong_mm3
    if metrics.get("branch_recovered") is not None and metrics["branch_recovered"] < min_branch_recovered:
        fixed = False  # a removed branch that wasn't added back leaves the piece count right but the tree short
    return "right" if fixed else "not fully fixed"
