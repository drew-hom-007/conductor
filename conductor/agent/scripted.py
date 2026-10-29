"""A scripted agent: fixed rules that use the same tools a model would, through a CaseSession.

It does what a careful person would do with a few extra minutes, written down in advance:

- Sure findings get the standard repair (delete the stray, bridge the gap, add the missing artery),
  each checked with QC; anything that makes a new problem is discarded and the case is queued.
- An unsure gap is bridged only if the CT along the break is clearly bright: median at least
  `clear_ratio` of the vessel next to it, and no 2 mm stretch below 0.5. It is bridged along the anatomy
  map's artery when there is one (that follows a curving vessel), else straight.
- Everything else that is unsure (strays, missing branches, gaps that aren't clearly bright) is queued.
- Occlusions are never touched; a case where only occlusions are left ends as "possible_occlusion".

It is both a test of the tool layer (no model needed) and a baseline a model-driven agent has to beat.
`clear_ratio` was set before the script was run on any benchmark.
"""

from __future__ import annotations

from conductor.agent.session import CaseSession

REPAIR_ORDER = {"stray_piece": 0, "gap": 1, "missing_branch": 2, "occlusion": 3}


def scripted_agent(session: CaseSession, clear_ratio: float = 0.7) -> None:
    findings = session.call("list_findings")["findings"]
    queued = []
    for f in sorted(findings, key=lambda f: REPAIR_ORDER.get(f["kind"], 9)):
        i, kind = f["index"], f["kind"]
        if kind == "occlusion":
            continue
        if not f["doubts"]:
            edit = {"stray_piece": ("draft_delete", {}), "gap": ("draft_bridge", {"path": "straight"}),
                    "missing_branch": ("draft_add_missing", {})}[kind]
            if not _try(session, edit[0], {"finding": i, **edit[1], "reason": "QC is sure; standard repair"}):
                queued.append(f"{kind} {i}: the standard repair made a new problem")
            continue
        if kind != "gap":
            queued.append(f"{kind} {i}: " + "; ".join(f["doubts"]))
            continue
        look = session.call("look_at_break", {"finding": i})
        path = "anatomy" if look.get("anatomy_path") else "straight"
        profile = look.get("anatomy_path") or look.get("straight_line")
        if profile and profile["median"] >= clear_ratio and profile["darkest"] >= 0.5:
            reason = (f"CT along the {path} path is {profile['median']}x the vessel, darkest 2 mm "
                      f"{profile['darkest']}x: clearly a gap")
            if _try(session, "draft_bridge", {"finding": i, "path": path, "reason": reason}):
                continue
            queued.append(f"gap {i}: bridging made a new problem")
        else:
            seen = "no CT profile" if not profile else f"CT {profile['median']}x, darkest {profile['darkest']}x"
            queued.append(f"gap {i}: not clearly bright ({seen})")

    check = session.call("check_draft")
    left = {f["kind"] for f in check["still_found"]}
    if queued or (left - {"occlusion"}):
        reasons = queued or [f"QC still finds {', '.join(sorted(left))} after repair"]
        session.call("finish", {"decision": "needs_person", "summary": "Left for a person: " + "; ".join(reasons)})
    elif left:
        session.call("finish", {"decision": "possible_occlusion",
                                "summary": "Everything else repaired and checked; a possible occlusion is left."})
    else:
        session.call("finish", {"decision": "repaired", "summary": "All findings repaired and checked."})


def _try(session: CaseSession, tool: str, args: dict) -> bool:
    """Make one edit and check it; keep it only if the check finds nothing new."""
    if "error" in session.call(tool, args):
        return False
    if session.call("check_draft")["new_problems"]:
        session.call("discard_draft")
        return False
    return True
