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
