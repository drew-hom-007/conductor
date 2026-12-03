import json

import numpy as np
import pytest
from shapes import ct_like, straight_vessel

from conductor.agent import scripted_agent
from conductor.audit import AuditLog
from conductor.benchmark import add_occlusion, make_case
from conductor.cli import main as cli
from conductor.core import count_pieces
from conductor.core.anatomy import AnatomyMap
from conductor.io import load_nifti, save_nifti
from conductor.pipeline import PASS, REFUSE, Case, Pipeline, QCStage, RepairStage
from conductor.profile import Profile, builtin_profiles, load_profile

ISO = (1.0, 1.0, 1.0)
# A profile without expected arteries, so the synthetic tube isn't checked for missing carotids.
BARE = Profile(name="bare", description="", tree=["t"], expected_arteries=[], fault_targets=[])


def artery_map(ref):
    return AnatomyMap({"t": ref.astype(np.int16)}, {"t": {1: "common_carotid_artery_left"}})


# --- profiles ---


def test_builtin_profiles_load_and_match_the_old_hard_coded_settings():
    assert {"carotid_cca", "arch_carotids"} <= set(builtin_profiles())
    p = load_profile("carotid_cca")
    assert p.expected_arteries == ["common_carotid_artery_right", "common_carotid_artery_left"]
    assert p.qc_options(True)["expected_arteries"] == p.expected_arteries
    assert p.qc_options(False)["expected_arteries"] == []  # without an anatomy map: the pairing rule
    assert p.qc == {"dark_fraction": 0.5, "local_mm": 15.0, "stray_max_mm3": 300.0, "max_side_drop_mm": 35.0}
    assert p.agent == {"clear_ratio": 0.7, "max_calls": 25} and len(p.sha) == 12
    arch = load_profile("arch_carotids")
    assert "internal_carotid_artery_left" in arch.expected_arteries


def test_a_bad_profile_says_what_is_wrong(tmp_path):
    f = tmp_path / "p.toml"
    f.write_text('name = "x"\ntree = ["a"]\nexpected_arteries = ["b"]\nfault_targets = []\n')
    with pytest.raises(ValueError, match="not in the tree: b"):
        load_profile(f)
    f.write_text('name = "x"\ntree = ["a"]\nexpected_arteries = []\nfault_targets = []\n[qc]\ndark = 1\n')
    with pytest.raises(ValueError, match="unknown setting"):
        load_profile(f)
    with pytest.raises(ValueError, match="built-in"):
        load_profile("no_such_profile")


# --- the pipeline ---


def test_a_clean_case_passes_every_stage():
    ref = straight_vessel()
    r = Pipeline([QCStage(), RepairStage(scripted_agent)], BARE).run(Case("c", ref, ISO, ct=ct_like(ref)))
    assert r.status == PASS and r.decision == "standard" and np.array_equal(r.mask, ref)
    assert [s.status for s in r.stages] == [PASS, PASS]


def test_sure_findings_get_the_standard_repair_without_the_agent():
    ref = straight_vessel()
    broken, ct, _ = make_case(ref, ISO, [{"kind": "gap", "length_mm": 4}], seed=1, image=ct_like(ref))
    calls = []
    r = Pipeline([QCStage(), RepairStage(lambda s: calls.append(1))], BARE).run(Case("c", broken, ISO, ct=ct))
    assert r.status == PASS and r.decision == "standard" and count_pieces(r.mask) == 1 and not calls


def test_unsure_findings_go_to_the_agent_and_a_half_dark_break_is_refused_with_a_reason():
    ref = straight_vessel()
    broken, ct, _ = add_occlusion(ref, ct_like(ref), ISO, 6.0, np.random.default_rng(0), dim_fraction=0.58)
    audit = AuditLog(None, "c")
    r = Pipeline([QCStage(), RepairStage(scripted_agent)], BARE).run(
        Case("c", broken, ISO, ct=ct, anatomy=artery_map(ref)), audit)
    assert r.status == REFUSE and r.decision == "needs_person" and np.array_equal(r.mask, broken)
    assert r.reasons == ["left for a person: the evidence is not clear"]
    assert r.stages[0].warnings and r.stages[0].warnings[0].startswith("unsure gap")
    events = [e["event"] for e in audit.events]
    assert events[0] == "start" and "tool_call" in events and events[-1] == "end"
    assert r.record["facts"].startswith("queued for review")  # built from the actions, not the model's text


def test_the_audit_log_is_written_as_it_happens(tmp_path):
    ref = straight_vessel()
    broken = ref.copy()
    broken[40:60] = False  # long, bright: unsure, the agent bridges it
    path = tmp_path / "a" / "c.jsonl"
    r = Pipeline([QCStage(), RepairStage(scripted_agent)], BARE).run(
        Case("c", broken, ISO, ct=ct_like(ref), anatomy=artery_map(ref)), AuditLog(path, "c"))
    assert r.status == PASS and r.decision == "repaired"
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert lines[0]["event"] == "start" and lines[0]["code"]["conductor"]
    assert lines[1]["profile"]["name"] == "bare"
    tools = [x["tool"] for x in lines if x["event"] == "tool_call"]
    assert "draft_bridge" in tools and tools[-1] == "finish"


# --- the command line ---


def test_conductor_case_runs_the_whole_pipeline_on_one_folder(tmp_path, capsys):
    ref = straight_vessel()
    broken, ct, _ = make_case(ref, ISO, [{"kind": "gap", "length_mm": 4}], seed=1, image=ct_like(ref))
    folder = tmp_path / "case_001"
    folder.mkdir()
    save_nifti(broken.astype(np.uint8), np.eye(4), folder / "mask.nii.gz")
    save_nifti(ct.astype(np.float32), np.eye(4), folder / "ct.nii.gz")
    cli(["case", str(folder), str(tmp_path / "out"), "--agent", "scripted"])
    assert "case_001: pass (standard)" in capsys.readouterr().out
    out = tmp_path / "out"
    assert count_pieces(load_nifti(out / "repaired.nii.gz").data > 0) == 1
    record = json.loads((out / "record.json").read_text())
    assert record["status"] == "pass" and record["qc"]["findings"]
    assert (out / "audit.jsonl").read_text().count("\n") >= 4


def test_the_standard_route_refuses_a_half_dark_gap_instead_of_bridging_it():
    ref = straight_vessel()
    broken = ref.copy()
    broken[46:54] = False
    ct = ct_like(ref)
    gap = ref & ~broken
    ct[gap] = 40 + (ct[gap] - 40) * 0.5
    r = Pipeline([QCStage(), RepairStage()], BARE).run(Case("c", broken, ISO, ct=ct))
    assert r.status == REFUSE and count_pieces(r.mask) == 2
    assert any("queued" in x for x in r.reasons)
