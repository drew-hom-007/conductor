import numpy as np
from shapes import ct_like, straight_vessel

from conductor.benchmark import make_case
from conductor.benchmark.score import repair_metrics
from conductor.core import count_pieces
from conductor.core.qc import check_mask
from conductor.core.repair import bridge, remove_piece, repair_and_verify

ISO = (1.0, 1.0, 1.0)


def test_bridge_joins_two_tips():
    ref = straight_vessel()
    broken = ref.copy()
    broken[48:54] = False
    new, added = bridge(broken, ISO, (45, 20, 20), (57, 20, 20))
    assert count_pieces(new) == 1 and added > 0
    assert not (new & ~ref).any() or (new & ~ref).sum() < 0.1 * added  # stays (almost) inside the vessel


def test_remove_piece_deletes_a_stray_but_never_the_main_tree():
    ref = straight_vessel()
    blob = np.zeros_like(ref)
    blob[50:53, 30:33, 30:33] = True
    new, removed = remove_piece(ref | blob, (51, 31, 31))
    assert removed == 27 and np.array_equal(new, ref)
    same, removed = remove_piece(ref | blob, (50, 20, 20))  # points at the main tree
    assert removed == 0 and np.array_equal(same, ref | blob)


def test_repair_fixes_gap_and_stray_and_qc_then_finds_nothing():
    ref = straight_vessel()
    plan = [{"kind": "gap", "length_mm": 4}, {"kind": "stray_piece"}]
    broken, ct, key = make_case(ref, ISO, plan, seed=1, image=ct_like(ref))
    report = check_mask(broken, ISO, image=ct)
    repaired, log = repair_and_verify(broken, ISO, report.findings, image=ct)
    assert sorted(a["done"] for a in log.actions) == ["bridged", "deleted piece"]
    assert log.after.n_pieces == 1 and log.after.findings == []
    m = repair_metrics(repaired, broken, ref, key)
    assert m["pieces_after"] == 1 and m["dice_after"] > m["dice_before"]
    assert m["cldice_after"] > 0.99 and m["wrong_additions_mm3"] < 20


def test_occlusion_is_never_filled():
    ref = straight_vessel()
    broken, ct, key = make_case(ref, ISO, [{"kind": "occlusion", "length_mm": 6}], seed=2, image=ct_like(ref))
    report = check_mask(broken, ISO, image=ct)
    repaired, log = repair_and_verify(broken, ISO, report.findings, image=ct)
    assert np.array_equal(repaired, broken)
    assert "clinician" in log.actions[0]["done"]
    assert [f.kind for f in log.after.findings] == ["occlusion"]  # still flagged after repair
    m = repair_metrics(repaired, broken, ref, key)
    assert m["filled_occlusion_mm3"] == 0
    assert m["dice_after"] == m["dice_before"] == 1.0  # the target leaves the blocked segment out


def test_sure_only_leaves_unsure_findings_alone_and_queues_them():
    ref = straight_vessel()
    broken, ct, key = make_case(ref, ISO, [{"kind": "occlusion", "length_mm": 6, "dim_fraction": 0.55}],
                                seed=2, image=ct_like(ref))
    [f] = check_mask(broken, ISO, image=ct).findings
    assert not f.sure  # half dark: too close to call
    repaired, log = repair_and_verify(broken, ISO, [f], image=ct, sure_only=True)
    assert np.array_equal(repaired, broken)
    assert "queued" in log.actions[0]["done"] and log.actions[0]["doubts"] == f.doubts
