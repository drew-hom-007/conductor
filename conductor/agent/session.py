"""A case session: the only way an agent (a model, a script, or a person) touches a case.

The agent can look closer at the evidence, try repairs on a draft copy, check the draft with QC, go
back to the last good draft, and finish with one decision. It can't run code, write files, or see the
answer key. The safety rules are enforced here, not left to the agent:

- Edits only change the draft. The case's own mask is never modified.
- A bridge is refused where QC called the break an occlusion, or where the CT along the chosen path is
  dark (below QC's dark cutoff): a blocked artery is never filled.
- An unsure finding (one with doubts) can't be edited before the agent has looked at it
  (look_at_break / look_at_location). An unsure gap is bridged only if the CT along the chosen path is
  clearly bright (median at least `clear_ratio` of the vessel, no 2 mm stretch below the dark cutoff):
  a half-dark break is never bridged by an agent, it goes to a person. The model decides inside these
  limits; it can't widen them.
- "repaired" is only accepted if the draft was checked after the last edit and QC found nothing left.
- What leaves the session is the last draft that passed a check (no new problems): unchecked or failed
  edits never go out.
- Every call is logged (tool, arguments, short result, time) and counted against a budget. Mistakes
  come back as {"error": ...} results, so the agent can recover; they are counted too.

TOOLS describes each tool (name, description, input schema) in the form tool-using models expect;
CaseSession.call(name, args) checks the arguments and runs it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from conductor.core.anatomy import AnatomyMap
from conductor.core.connectivity import label_pieces
from conductor.core.qc import Finding, QCReport, check_mask
from conductor.core.repair import add_structure, bridge, remove_piece

DECISIONS = {
    "repaired": "the draft fixes every finding; ready for a person to approve",
    "needs_person": "can't be settled from the evidence; a person should look (the draft keeps any checked fixes)",
    "possible_occlusion": "what's left looks like a blocked artery; a clinician should look",
}

_FINDING = {"type": "integer", "description": "index of the finding, from list_findings"}
_REASON = {"type": "string", "description": "one sentence: why, citing the evidence"}

TOOLS = [
    {"name": "list_findings",
     "description": "QC's findings for this case: kind, location (voxel), size, what to do, the evidence, "
                    "and doubts (reasons the call may be wrong; none = QC is sure).",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    {"name": "look_at_break",
     "description": "CT brightness inside a break (gap or occlusion finding), as a fraction of the vessel "
                    "next to it, every ~2 mm: along the straight line between the two ends, and along the "
                    "anatomy map's artery if there is one. Below 0.5 = dark (no contrast: possibly blocked).",
     "input_schema": {"type": "object", "properties": {"finding": _FINDING}, "required": ["finding"]}},
    {"name": "look_at_location",
     "description": "What lies around a finding's location: the anatomy map's tissues (artery, vein, bone, "
                    "other) within 4 mm, and the CT brightness there as a fraction of the main vessel.",
     "input_schema": {"type": "object", "properties": {"finding": _FINDING}, "required": ["finding"]}},
    {"name": "draft_bridge",
     "description": "Bridge a gap in the draft: 'straight' fills a tube between the two ends; 'anatomy' fills "
                    "the anatomy map's artery inside the break (follows a curving vessel). Refused for "
                    "occlusions and where the CT along the path is dark. For an unsure gap (one with doubts): "
                    "call look_at_break first, and it is only allowed if that path is clearly bright (median "
                    "at least 0.7x the vessel, no 2 mm stretch below 0.5); otherwise leave it for a person.",
     "input_schema": {"type": "object", "properties": {
         "finding": _FINDING,
         "path": {"type": "string", "enum": ["straight", "anatomy"]},
         "reason": _REASON}, "required": ["finding", "path", "reason"]}},
    {"name": "draft_delete",
     "description": "Delete the stray piece at a stray_piece finding from the draft (refused for the main tree). "
                    "For an unsure stray, call look_at_location first.",
     "input_schema": {"type": "object", "properties": {"finding": _FINDING, "reason": _REASON},
                      "required": ["finding", "reason"]}},
    {"name": "draft_add_missing",
     "description": "Add a missing artery to the draft from the anatomy map (missing_branch findings). "
                    "For an unsure one, call look_at_location first.",
     "input_schema": {"type": "object", "properties": {"finding": _FINDING, "reason": _REASON},
                      "required": ["finding", "reason"]}},
    {"name": "check_draft",
     "description": "Run QC on the draft. Returns what QC still finds and how much the draft changed. A "
                    "draft with no new problems becomes the checkpoint that discard_draft goes back to.",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    {"name": "discard_draft",
     "description": "Throw away the edits since the last good check (or all edits if there was none).",
     "input_schema": {"type": "object", "properties": {}, "required": []}},
    {"name": "finish",
     "description": "End the case with one decision: " + "; ".join(f"'{k}': {v}" for k, v in DECISIONS.items())
                    + ". 'repaired' needs a check_draft after the last edit that found nothing left.",
     "input_schema": {"type": "object", "properties": {
         "decision": {"type": "string", "enum": list(DECISIONS)},
         "summary": {"type": "string", "description": "two or three sentences for the person who reviews it"}},
         "required": ["decision", "summary"]}},
]
for _t in TOOLS:  # strict schemas: no extra arguments (checked again in _check_args)
    _t["input_schema"]["additionalProperties"] = False
_TOOL_BY_NAME = {t["name"]: t for t in TOOLS}
MAX_TEXT = 1000  # longest reason / summary accepted, in characters


@dataclass
class SessionResult:
    decision: str | None
    summary: str
    draft: np.ndarray
    actions: list[dict]  # one per edit, plus the final decision ("done": what happened)
    log: list[dict]
    calls: int = 0
    errors: int = 0
    rollbacks: int = 0
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


class CaseSession:
    def __init__(self, mask, spacing, findings: list[Finding], image=None, affine=None,
                 anatomy: AnatomyMap | None = None, qc_options: dict | None = None, max_calls: int = 25,
                 dark_fraction: float = 0.5, clear_ratio: float = 0.7, listener=None):
        self.original = np.asarray(mask) > 0
        self.sp = np.asarray(spacing, float)
        self.findings = list(findings)
        self.image = None if image is None else np.asarray(image)
        self.affine = affine
        self.anatomy = anatomy
        self.qc_options = dict(qc_options or {})
        self.max_calls = max_calls
        self.dark_fraction = dark_fraction
        self.draft = self.original.copy()
        self.checkpoint = self.original.copy()
        self.edited_since_check = False
        self.last_check: QCReport | None = None
        self.actions: list[dict] = []  # edits in the checkpoint, plus the final decision
        self.pending: list[dict] = []  # edits since the last good check
        self.log: list[dict] = []
        self.decision: str | None = None
        self.summary = ""
        self.clear_ratio = clear_ratio
        self.looked: set[int] = set()  # findings the agent has looked at
        self.calls = self.errors = self.rollbacks = 0
        self.t0 = time.time()
        self.listener = listener  # called with every log entry as it happens (e.g. an AuditLog)
        self._allowed = None if anatomy is None else ndimage.binary_dilation(anatomy.mask_of("artery"))
        self.vessel_hu = None
        if self.image is not None and self.original.any():
            labels, _ = label_pieces(self.original)
            main = int(np.argmax(np.bincount(labels.ravel())[1:])) + 1
            self.vessel_hu = float(np.median(self.image[labels == main]))

    # --- dispatch ----------------------------------------------------------------------------------

    def call(self, name: str, args: dict | None = None) -> dict:
        """Run one tool. Always returns a dict; problems come back as {"error": ...}."""
        args = dict(args or {})
        self.calls += 1
        if self.decision is not None:
            result = {"error": "the case is already finished"}
        elif self.calls > self.max_calls:
            result = {"error": f"out of budget ({self.max_calls} calls): finish now"}
            if name == "finish":
                result = self._run(name, args)
        else:
            result = self._run(name, args)
        self.errors += "error" in result
        entry = {"call": self.calls, "tool": name, "args": args, "t_s": round(time.time() - self.t0, 2),
                 "result": _short(result)}
        self.log.append(entry)
        if self.listener is not None:
            self.listener(entry)
        return result

    def _run(self, name, args):
        tool = _TOOL_BY_NAME.get(name)
        if tool is None:
            return {"error": f"unknown tool {name!r}; tools: {', '.join(_TOOL_BY_NAME)}"}
        problem = _check_args(tool["input_schema"], args)
        if problem:
            return {"error": problem}
        if "finding" in args and not 0 <= args["finding"] < len(self.findings):
            return {"error": f"no finding {args['finding']}; there are {len(self.findings)} (0..{len(self.findings) - 1})"}
        return getattr(self, "_" + name)(**args)

    def facts(self) -> str:
        """What actually happened, built from the action log (the model's own summary is not trusted for this)."""
        done = [a["done"] for a in self.actions]
        lost = [p["done"] for p in self.pending]
        parts = ["; ".join(done) if done else "no edits kept"]
        if lost:
            parts.append("edits not kept (never passed a check): " + "; ".join(lost))
        return ". ".join(parts) + "."

    def result(self) -> SessionResult:
        if self.decision is None:  # ran out of turns without finishing
            self.decision, self.summary = "needs_person", "The agent did not finish; left for a person."
            self.actions.append({"finding": None, "done": "queued for review: agent did not finish"})
        return SessionResult(self.decision, self.summary, self.checkpoint.copy(), self.actions, self.log,
                             self.calls, self.errors, self.rollbacks, round(time.time() - self.t0, 1))

    # --- looking ----------------------------------------------------------------------------------

    def _list_findings(self):
        warnings = [f"finding {i} ({f.kind}) is unsure: look at it before editing" for i, f in
                    enumerate(self.findings) if f.doubts and f.kind != "occlusion"]
        warnings += [f"finding {i} is a possible occlusion: it is never filled" for i, f in
                     enumerate(self.findings) if f.kind == "occlusion"]
        return {"warnings": warnings,
                "findings": [{"index": i, "kind": f.kind, "location_vox": f.location_vox, "size_mm": f.size_mm,
                              "action": f.action, "doubts": f.doubts, "evidence": _brief(f.evidence)}
                             for i, f in enumerate(self.findings)]}

    def _look_at_break(self, finding):
        f = self.findings[finding]
        if f.kind not in ("gap", "occlusion") or "tips_vox" not in f.evidence:
            return {"error": f"finding {finding} is a {f.kind}, not a break"}
        if self.image is None:
            return {"error": "no CT for this case"}
        a, b = (np.asarray(t) for t in f.evidence["tips_vox"])
        ref = f.evidence.get("nearby_vessel_hu") or self.vessel_hu
        out = {"tip_distance_mm": f.evidence.get("tip_distance_mm"), "vessel_hu": ref,
               "straight_line": _binned_ratios(self._line_points(a, b), a, b, self.sp, self.image, ref)}
        art = self._artery_in_break(a, b)
        out["anatomy_artery_voxels"] = None if art is None else int(len(art))
        out["anatomy_path"] = None if art is None or not len(art) else _binned_ratios(art, a, b, self.sp,
                                                                                     self.image, ref)
        out["warnings"] = [w for name in ("straight_line", "anatomy_path")
                           if (w := self._path_warning(name, out[name]))]
        self.looked.add(finding)
        return out

    def _look_at_location(self, finding):
        f = self.findings[finding]
        if f.location_vox is None:
            return {"error": "this finding has no location"}
        ball = self._ball(f.location_vox, 4.0)
        out = {}
        if self.anatomy is not None:
            out["tissue"] = self.anatomy.describe(ball, self.sp)["share_by_kind"]
        if self.image is not None and self.vessel_hu:
            inside = ball & self.draft
            out["ct_in_mask_vs_vessel"] = (round(float(np.median(self.image[inside])) / self.vessel_hu, 2)
                                           if inside.any() else None)
            out["ct_around_vs_vessel"] = round(float(np.median(self.image[ball & ~self.draft])) / self.vessel_hu, 2)
        if not out:
            return {"error": "no anatomy map or CT to look at"}
        self.looked.add(finding)
        return out

    # --- editing the draft ------------------------------------------------------------------------

    def _draft_bridge(self, finding, path, reason):
        f = self.findings[finding]
        if f.kind == "occlusion":
            return {"error": "refused: QC called this an occlusion (dark CT); occlusions are never filled"}
        if f.kind != "gap" or "tips_vox" not in f.evidence:
            return {"error": f"finding {finding} is a {f.kind}, not a gap"}
        a, b = (np.asarray(t) for t in f.evidence["tips_vox"])
        if f.doubts:
            refused = self._unsure_gap_refusal(finding, f, a, b, path)
            if refused:
                return {"error": refused}
        width = {}
        if path == "straight":
            allowed = None if self.anatomy is None else self._allowed | self.draft
            new, added = bridge(self.draft, self.sp, a, b, allowed=allowed, info=width)
        else:
            art = self._artery_in_break(a, b)
            if art is None or not len(art):
                return {"error": "no anatomy map artery inside this break; use path 'straight' or ask a person"}
            new = self.draft.copy()
            new[tuple(art.T)] = True
            labels, _ = label_pieces(new)
            if labels[tuple(a)] != labels[tuple(b)]:
                return {"error": "the anatomy map's artery doesn't connect the two ends here"}
            added = int(len(art))
        filled = new & ~self.draft
        if self.image is not None and self.vessel_hu and filled.any():
            ref = f.evidence.get("nearby_vessel_hu") or self.vessel_hu
            ratio = float(np.median(self.image[filled])) / ref
            if ratio < self.dark_fraction:
                return {"error": f"refused: the CT along this path is dark ({ratio:.2f}x the vessel); "
                                 "a possible occlusion is never filled"}
        self.draft = new
        self.edited_since_check = True
        self.pending.append({"finding": f.kind, "location_vox": f.location_vox, "done": f"bridged ({path})",
                             "voxels_added": added, "reason": reason, **({"width": width} if width else {})})
        out = {"ok": True, "voxels_added": added, "note": "draft changed; run check_draft before finishing"}
        if width.get("thin"):
            out["warnings"] = [f"the straight bridge is thinner than the vessel ({width['bridge_radius_mm']} vs "
                               f"{width['target_radius_mm']} mm radius): {width['width']}; the anatomy path may fit better"]
        return out

    def _draft_delete(self, finding, reason):
        f = self.findings[finding]
        if f.kind != "stray_piece":
            return {"error": f"finding {finding} is a {f.kind}, not a stray_piece"}
        if f.doubts and finding not in self.looked:
            return {"error": f"this finding is unsure: call look_at_location on finding {finding} first, "
                             "then call this tool again if the look supports it"}
        new, removed = remove_piece(self.draft, f.location_vox)
        if not removed:
            return {"error": "refused: that piece is the main vessel tree"}
        self.draft = new
        self.edited_since_check = True
        self.pending.append({"finding": f.kind, "location_vox": f.location_vox, "done": "deleted piece",
                             "voxels_removed": removed, "reason": reason})
        return {"ok": True, "voxels_removed": removed, "note": "draft changed; run check_draft before finishing"}

    def _draft_add_missing(self, finding, reason):
        f = self.findings[finding]
        if f.kind != "missing_branch":
            return {"error": f"finding {finding} is a {f.kind}, not a missing_branch"}
        if f.doubts and finding not in self.looked:
            return {"error": f"this finding is unsure: call look_at_location on finding {finding} first, "
                             "then call this tool again if the look supports it"}
        s = None if self.anatomy is None else self.anatomy.structure(f.evidence.get("structure", ""))
        if s is None:
            return {"error": "no anatomy map structure for this finding"}
        self.draft, added = add_structure(self.draft, s)
        self.edited_since_check = True
        self.pending.append({"finding": f.kind, "location_vox": f.location_vox,
                             "done": f"added {f.evidence['structure']} from anatomy map", "voxels_added": added,
                             "reason": reason})
        return {"ok": True, "voxels_added": added, "note": "draft changed; run check_draft before finishing"}

    def _check_draft(self):
        report = check_mask(self.draft, self.sp, image=self.image, affine=self.affine, anatomy=self.anatomy,
                            **self.qc_options)
        before = {(f.kind, _near_key(f)) for f in self.findings}
        new = [f for f in report.findings if (f.kind, _near_key(f)) not in before]
        self.last_check = report
        self.edited_since_check = False
        if not new:
            self.checkpoint = self.draft.copy()
            self.actions += self.pending
            self.pending = []
        warnings = ([f"{report.n_pieces} pieces: the vessel tree is still broken"] if report.n_pieces > 1 else [])
        warnings += [f"still to handle: {f.kind} at {f.location_vox}" for f in report.findings if f.kind != "occlusion"]
        warnings += [f"new problem made by the draft: {f.kind} at {f.location_vox}" for f in new]
        return {"warnings": warnings, "pieces": report.n_pieces,
                "still_found": [{"kind": f.kind, "location_vox": f.location_vox, "doubts": f.doubts}
                                for f in report.findings],
                "new_problems": [f"{f.kind} at {f.location_vox}" for f in new],
                "voxels_added": int((self.draft & ~self.original).sum()),
                "voxels_removed": int((self.original & ~self.draft).sum()),
                "checkpoint": "saved" if not new else "not saved: the draft made something new"}

    def _discard_draft(self):
        self.draft = self.checkpoint.copy()
        self.edited_since_check = False
        self.rollbacks += 1
        dropped, self.pending = len(self.pending), []
        return {"ok": True, "edits_dropped": dropped, "note": "draft is back at the last good check"}

    def _finish(self, decision, summary):
        if self.edited_since_check:
            return {"error": "the draft has unchecked edits: run check_draft (or discard_draft) first"}
        if decision == "possible_occlusion":
            # "possible occlusion" means: everything else is fixed and checked, only the occlusion is left.
            if self.last_check is None:
                return {"error": "run check_draft first: 'possible_occlusion' needs a check that shows only an "
                                 "occlusion is left"}
            if self.pending:
                return {"error": "the last check found new problems: discard_draft, then check_draft again"}
            left = [f for f in self.last_check.findings if f.kind != "occlusion"]
            if left:
                what = ", ".join(f"{f.kind} at {f.location_vox}" for f in left)
                return {"error": f"QC still finds more than an occlusion: {what}. Fix it if the evidence is clear "
                                 "(look_at_break / look_at_location first if it is unsure), check_draft, then finish "
                                 "as 'possible_occlusion'; if it can't be fixed, finish as 'needs_person'"}
        if decision == "repaired":
            if self.last_check is None:
                return {"error": "run check_draft before finishing as 'repaired'"}
            if self.pending:
                return {"error": "the last check found new problems: discard_draft, then finish"}
            if self.last_check.findings:
                left = ", ".join(f.kind for f in self.last_check.findings)
                return {"error": f"QC still finds: {left}. Fix it if the evidence is clear (look at it first if it is "
                                 "unsure), then check_draft again; finish as 'needs_person' or 'possible_occlusion' "
                                 "only if it can't be fixed"}
        self.decision, self.summary = decision, summary
        if decision != "repaired":
            self.actions.append({"finding": None, "done": f"queued for review: {decision}"})
        untouched = [f"finding {i} ({f.kind}) was left as it was" for i, f in enumerate(self.findings)
                     if f.kind != "occlusion"
                     and not any(a.get("location_vox") == f.location_vox for a in self.actions)]
        return {"ok": True, "decision": decision, "warnings": untouched if decision != "repaired" else []}

    # --- helpers ----------------------------------------------------------------------------------

    def _unsure_gap_refusal(self, finding, f, a, b, path) -> str | None:
        """Why an unsure gap may not be bridged along `path` (None if it may)."""
        if finding not in self.looked:
            return (f"this gap is unsure: call look_at_break on finding {finding} first, then call draft_bridge "
                    "again on the path that the look shows clearly bright")
        if self.image is None:
            return "no CT to confirm the break is bright: leave it for a person"
        ref = f.evidence.get("nearby_vessel_hu") or self.vessel_hu
        pts = self._line_points(a, b) if path == "straight" else self._artery_in_break(a, b)
        profile = None if pts is None or not len(pts) else _binned_ratios(pts, a, b, self.sp, self.image, ref)
        if profile is None:
            return f"no CT samples along the {path} path: leave it for a person"
        if profile["median"] < self.clear_ratio or profile["darkest"] < self.dark_fraction:
            return (f"refused: this unsure break is not clearly bright along the {path} path (median "
                    f"{profile['median']}x, darkest {profile['darkest']}x; needs at least {self.clear_ratio}x "
                    f"and no stretch below {self.dark_fraction}x). Leave it for a person or a clinician.")
        return None

    def _path_warning(self, name, profile) -> str | None:
        """One plain sentence about a CT profile along a path (numbers first, for a small model)."""
        if profile is None:
            return None
        path = "straight line" if name == "straight_line" else "anatomy path"
        m, d = profile["median"], profile["darkest"]
        if d < self.dark_fraction:
            return f"{path}: a 2 mm stretch is dark ({d}x, below {self.dark_fraction}x): possibly blocked here"
        if m >= self.clear_ratio:
            return f"{path}: clearly bright (median {m}x, darkest {d}x): qualifies for draft_bridge"
        return f"{path}: in between (median {m}x, needs {self.clear_ratio}x): not clearly bright"

    def _artery_in_break(self, a, b):
        """Anatomy-map artery voxels outside the draft, between the two ends of the break; None without a map.

        Only voxels whose position along the a -> b direction lies between the two ends count: a ball
        around the midpoint also reaches past the ends, into tissue that has nothing to do with the break.
        """
        if self.anatomy is None:
            return None
        mid = (a + b) / 2
        length = float(np.linalg.norm((a - b) * self.sp))
        pts = np.argwhere(self._ball(mid, length / 2 + 1.0) & self.anatomy.mask_of("artery") & ~self.draft)
        along = ((pts - a) * self.sp) @ ((b - a) * self.sp / max(length, 1e-9))
        return pts[(along >= 0) & (along <= length)]

    def _line_points(self, a, b):
        length = float(np.linalg.norm((b - a) * self.sp))
        t = np.linspace(0.0, 1.0, max(int(np.ceil(length / 0.5)) + 1, 2))
        vox = np.unique(np.round(a + t[:, None] * (b - a)).astype(int), axis=0)
        return vox[~self.draft[tuple(vox.T)]]

    def _ball(self, center, mm):
        c = np.asarray(center, float)
        half = np.ceil(mm / self.sp).astype(int) + 1
        lo = np.maximum(np.floor(c).astype(int) - half, 0)
        hi = np.minimum(np.ceil(c).astype(int) + half + 1, self.original.shape)
        box = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
        pts = (np.indices(self.original[box].shape).reshape(3, -1).T + lo - c) * self.sp
        out = np.zeros(self.original.shape, bool)
        out[box] = (np.linalg.norm(pts, axis=1) <= mm).reshape(self.original[box].shape)
        return out


def _binned_ratios(pts, a, b, sp, image, ref, bin_mm=2.0, min_samples=3):
    """Median CT / ref of the points, in bins of `bin_mm` along the a -> b direction.

    "darkest" only counts bins with at least `min_samples` points (when any bin has that many): a bin
    with one or two voxels is mostly noise. A straight line has few points per bin, so it uses them all.
    """
    if not len(pts) or not ref:
        return None
    axis = (b - a) * sp
    length = float(np.linalg.norm(axis))
    along = ((pts - a) * sp) @ (axis / max(length, 1e-9))
    bins = np.floor(along / bin_mm).astype(int)
    vals = image[tuple(pts.T)] / ref
    keys = np.unique(bins)
    ratios = [round(float(np.median(vals[bins == k])), 2) for k in keys]
    counts = [int((bins == k).sum()) for k in keys]
    solid = [r for r, n in zip(ratios, counts) if n >= min_samples] or ratios
    return {"ratios": ratios, "samples_per_bin": counts, "median": round(float(np.median(vals)), 2),
            "darkest": min(solid), "samples": int(len(pts))}


def _near_key(f: Finding):
    """Findings within ~5 voxels count as the same place."""
    return None if f.location_vox is None else tuple(int(v) // 5 for v in f.location_vox)


def _brief(evidence: dict) -> dict:
    return {k: v for k, v in evidence.items() if k not in ("tips_vox", "anatomy")}


def _short(result: dict) -> dict:
    """What goes in the log: the result without long lists."""
    return {k: (f"<{len(v)} items>" if isinstance(v, list) and len(v) > 6 else v) for k, v in result.items()}


_TYPES = {"integer": int, "string": str, "object": dict, "boolean": bool, "number": (int, float)}


def _check_args(schema: dict, args: dict) -> str | None:
    props = schema.get("properties", {})
    for k in schema.get("required", []):
        if k not in args:
            return f"missing argument {k!r}"
    for k, v in args.items():
        if k not in props:
            return f"unknown argument {k!r}; allowed: {', '.join(props) or 'none'}"
        p = props[k]
        if not isinstance(v, _TYPES[p["type"]]) or (p["type"] == "integer" and isinstance(v, bool)):
            return f"argument {k!r} must be a {p['type']}"
        if "enum" in p and v not in p["enum"]:
            return f"argument {k!r} must be one of {p['enum']}"
        if p["type"] == "string" and len(v) > MAX_TEXT:
            return f"argument {k!r} is too long ({len(v)} characters; at most {MAX_TEXT})"
    return None
