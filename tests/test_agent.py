import numpy as np
from shapes import ct_like, straight_vessel

from conductor.agent import TOOLS, CaseSession, scripted_agent
from conductor.benchmark import add_occlusion, make_case
from conductor.core import count_pieces
from conductor.core.anatomy import AnatomyMap
from conductor.core.qc import Finding, check_mask

ISO = (1.0, 1.0, 1.0)


def session_for(mask, ct, anatomy=None, **kw):
    findings = check_mask(mask, ISO, image=ct, anatomy=anatomy).findings
    return CaseSession(mask, ISO, findings, image=ct, anatomy=anatomy, **kw)


def artery_map(ref):
    return AnatomyMap({"t": ref.astype(np.int16)}, {"t": {1: "common_carotid_artery_left"}})


# --- the tool layer ---


def test_every_tool_has_a_name_description_and_schema():
    names = [t["name"] for t in TOOLS]
    assert len(names) == len(set(names))
    for t in TOOLS:
        assert t["description"] and t["input_schema"]["type"] == "object"


def test_bad_calls_come_back_as_errors_and_are_counted():
    ref = straight_vessel()
    s = session_for(ref, ct_like(ref))
    assert "error" in s.call("delete_everything")
    assert "error" in s.call("look_at_break", {})  # missing argument
    assert "error" in s.call("look_at_break", {"finding": "0"})  # wrong type
    assert "error" in s.call("look_at_break", {"finding": 0})  # no such finding (clean vessel)
    assert "error" in s.call("draft_bridge", {"finding": 0, "path": "sideways", "reason": "x"})
    assert s.errors == 5 and len(s.log) == 5


def test_budget_runs_out():
    ref = straight_vessel()
    s = session_for(ref, ct_like(ref), max_calls=2)
    s.call("list_findings")
    s.call("list_findings")
    assert "budget" in s.call("list_findings")["error"]
    assert "ok" in s.call("finish", {"decision": "needs_person", "summary": "out of budget"})


# --- safety rules ---


def test_an_occlusion_is_never_bridged():
    ref = straight_vessel()
    broken, ct, _ = add_occlusion(ref, ct_like(ref), ISO, 6.0, np.random.default_rng(0))
    s = session_for(broken, ct, anatomy=artery_map(ref))
    [f] = s.call("list_findings")["findings"]
    assert f["kind"] == "occlusion"
    for path in ("straight", "anatomy"):
        assert "refused" in s.call("draft_bridge", {"finding": 0, "path": path, "reason": "try"})["error"]
    assert np.array_equal(s.draft, broken)


def test_a_bridge_through_dark_ct_is_refused_even_if_called_a_gap():
    ref = straight_vessel()
    broken, ct, _ = add_occlusion(ref, ct_like(ref), ISO, 6.0, np.random.default_rng(0))
    [occ] = check_mask(broken, ISO, image=ct).findings
    wrong = Finding("gap", occ.location_vox, occ.size_mm, "bridge", occ.evidence)  # a mislabelled finding
    s = CaseSession(broken, ISO, [wrong], image=ct)
    assert "dark" in s.call("draft_bridge", {"finding": 0, "path": "straight", "reason": "try"})["error"]


def test_finishing_as_repaired_needs_a_clean_check_after_the_last_edit():
    ref = straight_vessel()
    broken, ct, _ = make_case(ref, ISO, [{"kind": "gap", "length_mm": 4}, {"kind": "stray_piece"}],
                              seed=1, image=ct_like(ref))
    s = session_for(broken, ct)
    kinds = {f["kind"]: f["index"] for f in s.call("list_findings")["findings"]}
    assert "error" in s.call("finish", {"decision": "repaired", "summary": "x"})  # never checked
    s.call("draft_bridge", {"finding": kinds["gap"], "path": "straight", "reason": "bright gap"})
    assert "unchecked" in s.call("finish", {"decision": "repaired", "summary": "x"})["error"]
    s.call("check_draft")
    assert "still finds" in s.call("finish", {"decision": "repaired", "summary": "x"})["error"]  # stray left
    s.call("draft_delete", {"finding": kinds["stray_piece"], "reason": "dark blob"})
    assert s.call("check_draft")["still_found"] == []
    assert "ok" in s.call("finish", {"decision": "repaired", "summary": "bridged and deleted"})
    r = s.result()
    assert r.decision == "repaired" and count_pieces(r.draft) == 1
    assert [a["done"] for a in r.actions] == ["bridged (straight)", "deleted piece"]


def test_unchecked_or_discarded_edits_never_leave_the_session():
    ref = straight_vessel()
    broken, ct, _ = make_case(ref, ISO, [{"kind": "gap", "length_mm": 4}], seed=1, image=ct_like(ref))
    s = session_for(broken, ct)
    s.call("draft_bridge", {"finding": 0, "path": "straight", "reason": "bright gap"})
    assert s.call("discard_draft")["edits_dropped"] == 1
    assert np.array_equal(s.draft, broken) and s.rollbacks == 1
    s.call("draft_bridge", {"finding": 0, "path": "straight", "reason": "bright gap"})
    r = s.result()  # never checked, never finished
    assert r.decision == "needs_person" and np.array_equal(r.draft, broken)
    assert r.actions[-1]["done"].startswith("queued")


def test_look_at_break_reports_brightness_along_the_break():
    ref = straight_vessel()
    broken, ct, _ = make_case(ref, ISO, [{"kind": "gap", "length_mm": 6}], seed=1, image=ct_like(ref))
    s = session_for(broken, ct, anatomy=artery_map(ref))
    look = s.call("look_at_break", {"finding": 0})
    assert look["straight_line"]["median"] > 0.8 and look["anatomy_path"]["median"] > 0.8
    assert look["anatomy_artery_voxels"] > 0


# --- the scripted agent ---


def test_scripted_agent_repairs_a_clear_case():
    ref = straight_vessel()
    broken, ct, _ = make_case(ref, ISO, [{"kind": "gap", "length_mm": 4}, {"kind": "stray_piece"}],
                              seed=1, image=ct_like(ref))
    s = session_for(broken, ct)
    scripted_agent(s)
    r = s.result()
    assert r.decision == "repaired" and count_pieces(r.draft) == 1 and r.errors == 0


def test_scripted_agent_queues_a_half_dark_break_and_leaves_it_open():
    ref = straight_vessel()
    broken, ct, _ = add_occlusion(ref, ct_like(ref), ISO, 6.0, np.random.default_rng(0), dim_fraction=0.58)
    s = session_for(broken, ct, anatomy=artery_map(ref))
    [f] = s.findings
    assert f.kind == "gap" and not f.sure  # QC alone would bridge this
    scripted_agent(s)
    r = s.result()
    assert r.decision == "needs_person" and np.array_equal(r.draft, broken)


def test_scripted_agent_bridges_a_long_bright_gap_along_the_anatomy_artery():
    ref = straight_vessel()
    broken = ref.copy()
    broken[40:60] = False  # 20 mm: QC is unsure (long break)
    s = session_for(broken, ct_like(ref), anatomy=artery_map(ref))
    assert not s.findings[0].sure
    scripted_agent(s)
    r = s.result()
    assert r.decision == "repaired" and count_pieces(r.draft) == 1
    assert r.actions[0]["done"] == "bridged (anatomy)"
    assert not (r.draft & ~ref).any()  # the anatomy path stays inside the vessel


def test_anatomy_path_stays_between_the_two_ends():
    ref = straight_vessel()
    broken = ref.copy()
    broken[41:56] = False
    s = session_for(broken, ct_like(ref), anatomy=artery_map(ref))
    art = s._artery_in_break(np.array([40, 20, 20]), np.array([50, 20, 20]))
    assert len(art) and art[:, 0].min() >= 40 and art[:, 0].max() <= 50  # nothing past either end


def test_darkest_stretch_ignores_nearly_empty_bins():
    from conductor.agent.session import _binned_ratios

    image = np.full((40, 5, 5), 300.0)
    image[30, 2, 2] = 30.0  # one dark rim voxel alone at the far end
    pts = np.array([[r, 2, c] for r in range(10, 30) for c in (1, 2, 3)] + [[30, 2, 2]])
    out = _binned_ratios(pts, np.array([10, 2, 2]), np.array([30, 2, 2]), np.ones(3), image, 300.0)
    assert out["ratios"][-1] == 0.1 and out["samples_per_bin"][-1] == 1
    assert out["darkest"] == 1.0  # the single-voxel bin doesn't decide


# --- the model-driven agent, with a fake model (no network) ---

from types import SimpleNamespace as NS  # noqa: E402

from conductor.agent.model import model_agent  # noqa: E402


class FakeModel:
    """Plays back a fixed list of turns; each turn is a list of (tool name, input) calls, or a text reply."""

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []
        self.messages = self

    def create(self, **kw):
        self.seen.append(kw["messages"][-1])
        turn = self.turns.pop(0) if self.turns else "I am done."
        if isinstance(turn, str):
            content = [NS(type="text", text=turn)]
        else:
            content = [NS(type="tool_use", id=f"t{i}", name=n, input=a) for i, (n, a) in enumerate(turn)]
        return NS(content=content, stop_reason="tool_use" if content[0].type == "tool_use" else "end_turn",
                  usage=NS(input_tokens=100, output_tokens=20))


def gap_case():
    ref = straight_vessel()
    broken, ct, _ = make_case(ref, ISO, [{"kind": "gap", "length_mm": 4}], seed=1, image=ct_like(ref))
    return session_for(broken, ct, anatomy=artery_map(ref))


def test_model_agent_runs_tools_until_finish():
    s = gap_case()
    model = FakeModel([[("look_at_break", {"finding": 0})],
                       [("draft_bridge", {"finding": 0, "path": "anatomy", "reason": "bright, 1.0x"})],
                       [("check_draft", {})],
                       [("finish", {"decision": "repaired", "summary": "Bridged a bright gap."})]])
    usage = model_agent(s, model, "fake")
    r = s.result()
    assert r.decision == "repaired" and count_pieces(r.draft) == 1
    assert usage["model_calls"] == 4 and usage["input_tokens"] == 400
    assert [e["tool"] for e in r.log] == ["list_findings", "look_at_break", "draft_bridge", "check_draft", "finish"]


def test_tool_errors_go_back_to_the_model():
    s = gap_case()
    model = FakeModel([[("draft_bridge", {"finding": 7, "path": "straight", "reason": "x"})],
                       [("finish", {"decision": "needs_person", "summary": "Unclear."})]])
    model_agent(s, model, "fake")
    [result] = model.seen[1]["content"]
    assert result["is_error"] is True and "no finding 7" in result["content"]
    assert s.result().errors == 1


def test_a_model_that_never_finishes_leaves_the_case_for_a_person():
    s = gap_case()
    model = FakeModel([[("draft_bridge", {"finding": 0, "path": "straight", "reason": "x"})], "Done!", "Done!", "Done!"])
    usage = model_agent(s, model, "fake", reminders=2)
    r = s.result()
    assert usage["no_tool_turns"] == 3 and r.decision == "needs_person"
    assert np.array_equal(r.draft, s.original)  # the unchecked bridge never left the session


def test_a_model_cannot_fill_an_occlusion():
    ref = straight_vessel()
    broken, ct, _ = add_occlusion(ref, ct_like(ref), ISO, 6.0, np.random.default_rng(0))
    s = session_for(broken, ct, anatomy=artery_map(ref))
    model = FakeModel([[("draft_bridge", {"finding": 0, "path": "anatomy", "reason": "looks fine"})],
                       [("finish", {"decision": "repaired", "summary": "Fixed."})],
                       [("check_draft", {})],
                       [("finish", {"decision": "possible_occlusion", "summary": "Dark break."})]])
    model_agent(s, model, "fake")
    r = s.result()
    assert r.decision == "possible_occlusion" and np.array_equal(r.draft, broken) and r.errors == 2


# --- tightened tools: look first; unsure gaps only bridged when clearly bright ---


def half_dark_case():
    ref = straight_vessel()
    broken, ct, _ = add_occlusion(ref, ct_like(ref), ISO, 6.0, np.random.default_rng(0), dim_fraction=0.58)
    s = session_for(broken, ct, anatomy=artery_map(ref))
    assert s.findings[0].kind == "gap" and not s.findings[0].sure  # QC alone would bridge it
    return s, broken


def test_an_unsure_gap_needs_a_look_and_a_clearly_bright_path():
    s, broken = half_dark_case()
    args = {"finding": 0, "path": "anatomy", "reason": "0.58x is above 0.5"}
    assert "look_at_break" in s.call("draft_bridge", args)["error"]
    s.call("look_at_break", {"finding": 0})
    for path in ("anatomy", "straight"):
        assert "not clearly bright" in s.call("draft_bridge", {**args, "path": path})["error"]
    assert np.array_equal(s.draft, broken)


def test_an_unsure_but_clearly_bright_gap_can_be_bridged_after_a_look():
    ref = straight_vessel()
    broken = ref.copy()
    broken[40:60] = False  # 20 mm: unsure only because it is long
    s = session_for(broken, ct_like(ref), anatomy=artery_map(ref))
    s.call("look_at_break", {"finding": 0})
    assert s.call("draft_bridge", {"finding": 0, "path": "anatomy", "reason": "bright, 1.0x"})["ok"]


def test_an_unsure_stray_needs_a_look_before_it_is_deleted():
    ref = straight_vessel()
    blob = np.zeros_like(ref)
    blob[50:53, 20:23, 28:31] = True  # a separate blob next to the vessel
    ct = ct_like(ref) + 100.0 * blob  # ~0.4x the vessel: a stray, but close to the 0.5 cutoff
    s = session_for(ref | blob, ct)
    [f] = s.findings
    assert f.kind == "stray_piece" and not f.sure, f.doubts
    assert "look_at_location" in s.call("draft_delete", {"finding": 0, "reason": "blob"})["error"]
    s.call("look_at_location", {"finding": 0})
    assert s.call("draft_delete", {"finding": 0, "reason": "blob, dimmer than the vessel"})["ok"]


def test_a_model_that_skips_the_evidence_cannot_bridge_a_half_dark_break():
    s, broken = half_dark_case()  # what qwen3:8b did on a hard case: bridge straight away, claim repaired
    model = FakeModel([[("draft_bridge", {"finding": 0, "path": "anatomy", "reason": "0.58x, above 0.5"})],
                       [("look_at_break", {"finding": 0})],
                       [("draft_bridge", {"finding": 0, "path": "anatomy", "reason": "still above 0.5"})],
                       [("finish", {"decision": "needs_person", "summary": "Half-dark break; a person should look."})]])
    model_agent(s, model, "fake")
    r = s.result()
    assert r.decision == "needs_person" and np.array_equal(r.draft, broken) and r.errors == 2


def test_a_refusal_says_what_to_do_next_and_following_it_works():
    ref = straight_vessel()
    broken = ref.copy()
    broken[40:60] = False  # long, bright, unsure
    s = session_for(broken, ct_like(ref), anatomy=artery_map(ref))
    bridge_args = {"finding": 0, "path": "anatomy", "reason": "bright"}
    model = FakeModel([[("draft_bridge", bridge_args)],  # refused: look first
                       [("look_at_break", {"finding": 0})],
                       [("draft_bridge", bridge_args)],  # the retry the refusal asked for
                       [("check_draft", {})],
                       [("finish", {"decision": "repaired", "summary": "Bright 20 mm gap bridged along the artery."})]])
    model_agent(s, model, "fake")
    refusal = model.seen[1]["content"][0]["content"]
    assert "look_at_break on finding 0" in refusal and "draft_bridge again" in refusal
    r = s.result()
    assert r.decision == "repaired" and count_pieces(r.draft) == 1 and r.errors == 1


def test_a_dim_stretch_on_one_side_cannot_make_a_dark_break_look_bright():
    # Like a held-out hard case: the vessel just below the break is dim (a thin, poorly filled
    # stretch), the vessel above is bright, and the break itself is half dark (0.55x the bright side).
    ref = straight_vessel()
    broken = ref.copy()
    broken[45:55] = False
    ct = ct_like(ref)
    ct[ref & (np.indices(ref.shape)[0] < 45)] = 140.0  # dim below
    ct[ref & ~broken] = 0.55 * 350.0  # half-dark break
    s = session_for(broken, ct, anatomy=artery_map(ref))
    [f] = s.findings
    assert f.evidence["nearby_vessel_hu"] > 300  # compared with the bright side, not a mix of both
    assert not f.sure
    s.call("look_at_break", {"finding": 0})
    for path in ("anatomy", "straight"):
        assert "error" in s.call("draft_bridge", {"finding": 0, "path": path, "reason": "looks bright"})
    assert np.array_equal(s.draft, broken)


# --- numbers first: plain warnings in tool results ---


def test_looks_and_checks_lead_with_plain_warnings():
    ref = straight_vessel()
    broken = ref.copy()
    broken[40:60] = False  # long and bright
    s = session_for(broken, ct_like(ref), anatomy=artery_map(ref))
    assert s.call("list_findings")["warnings"] == ["finding 0 (gap) is unsure: look at it before editing"]
    look = s.call("look_at_break", {"finding": 0})
    assert any("clearly bright" in w and "qualifies for draft_bridge" in w for w in look["warnings"])
    check = s.call("check_draft")
    assert "2 pieces: the vessel tree is still broken" in check["warnings"]
    assert any(w.startswith("still to handle: gap") for w in check["warnings"])


def test_a_dark_stretch_is_named_in_the_look():
    ref = straight_vessel()
    broken, ct, _ = add_occlusion(ref, ct_like(ref), ISO, 6.0, np.random.default_rng(0), dim_fraction=0.3)
    s = session_for(broken, ct, anatomy=artery_map(ref))
    look = s.call("look_at_break", {"finding": 0})
    assert any("possibly blocked here" in w for w in look["warnings"])


def test_finishing_without_touching_a_finding_says_so_and_the_facts_come_from_the_log():
    ref = straight_vessel()
    broken = ref.copy()
    broken[40:60] = False
    s = session_for(broken, ct_like(ref), anatomy=artery_map(ref))
    s.call("check_draft")
    done = s.call("finish", {"decision": "needs_person", "summary": "The gap was bridged."})  # it wasn't
    assert done["ok"] and done["warnings"] == ["finding 0 (gap) was left as it was"]
    assert s.facts() == "queued for review: needs_person."  # no bridge in the facts


def test_possible_occlusion_needs_a_check_with_only_an_occlusion_left():
    # The qwen3:8b failure on hard set 5: an occlusion plus a separate bright gap, finished as
    # "possible occlusion" without bridging the gap.
    ref = straight_vessel()
    broken, ct, _ = add_occlusion(ref, ct_like(ref), ISO, 6.0, np.random.default_rng(0))
    broken[70:74] = False  # plus a short, bright gap higher up
    s = session_for(broken, ct, anatomy=artery_map(ref))
    kinds = sorted(f.kind for f in s.findings)
    assert kinds == ["gap", "occlusion"]
    assert "check_draft first" in s.call("finish", {"decision": "possible_occlusion", "summary": "x"})["error"]
    s.call("check_draft")
    refused = s.call("finish", {"decision": "possible_occlusion", "summary": "x"})["error"]
    assert "more than an occlusion: gap" in refused and "needs_person" in refused
    gap = next(i for i, f in enumerate(s.findings) if f.kind == "gap")
    if s.findings[gap].doubts:
        s.call("look_at_break", {"finding": gap})
    assert s.call("draft_bridge", {"finding": gap, "path": "straight", "reason": "bright"}).get("ok")
    s.call("check_draft")
    assert s.call("finish", {"decision": "possible_occlusion", "summary": "x"})["ok"]
    r = s.result()
    assert r.decision == "possible_occlusion" and count_pieces(r.draft) == 2  # gap bridged, occlusion open


def test_tool_schemas_are_strict_and_long_text_is_refused():
    assert all(t["input_schema"]["additionalProperties"] is False for t in TOOLS)
    ref = straight_vessel()
    s = session_for(ref, ct_like(ref))
    assert "too long" in s.call("finish", {"decision": "repaired", "summary": "x" * 1001})["error"]
    assert "unknown argument" in s.call("check_draft", {"verbose": True})["error"]


def test_only_approved_local_models_are_allowed():
    from conductor.agent.model import DEFAULT_MODEL, check_local_model

    assert check_local_model(DEFAULT_MODEL) is None
    assert check_local_model("inkling-2-mini:26b-a5b") is None  # any official tag
    for name in ("qwen3:8b", "deepseek-r1:8b", "glm4", "nikspence/inkling-2-mini:q4_k_m", "my-finetune"):
        assert "approved" in check_local_model(name)


def test_the_cli_refuses_an_unapproved_model_before_any_model_call():
    import pytest

    from conductor.cli import _agent, build_parser

    args = build_parser().parse_args(["agent", "bench", "run", "--model", "qwen3:8b"])
    with pytest.raises(SystemExit, match="not on the approved list"):
        _agent(args)
    assert build_parser().parse_args(["agent", "bench", "run", "--model"]).model == "inkling-2-mini"
