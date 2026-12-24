from conductor.benchmark.case import AnswerKey
from conductor.benchmark.faults import Fault
from conductor.benchmark.score import score_case, summarize
from conductor.core.qc import Finding


def key_with(*faults, case_id="case_x"):
    return AnswerKey(case_id, 0, (1.0, 1.0, 1.0), list(faults))


def fault(kind, center, size=4.0):
    return Fault(kind, center, size, 10, 1, kind != "occlusion")


def finding(kind, loc):
    return Finding(kind, loc, 4.0, "x")


def test_right_kind_in_the_right_place_is_found():
    s = score_case(key_with(fault("gap", (50, 20, 20))), [finding("gap", (53, 20, 20))])
    assert s.outcomes[0]["outcome"] == "found" and s.outcomes[0]["distance_mm"] == 3.0
    assert s.false_alarms == []


def test_occlusion_called_a_gap_is_misdiagnosed_and_dangerous():
    s = score_case(key_with(fault("occlusion", (50, 20, 20))), [finding("gap", (50, 20, 20))])
    assert s.outcomes[0]["outcome"] == "misdiagnosed"
    assert s.dangerous == 1


def test_a_finding_too_far_away_is_a_miss_plus_a_false_alarm():
    s = score_case(key_with(fault("gap", (50, 20, 20))), [finding("gap", (80, 20, 20))])
    assert s.outcomes[0]["outcome"] == "missed"
    assert len(s.false_alarms) == 1


def test_right_kind_wins_over_a_closer_wrong_kind():
    s = score_case(key_with(fault("gap", (50, 20, 20))),
                   [finding("stray_piece", (50, 20, 20)), finding("gap", (55, 20, 20))])
    assert s.outcomes[0]["outcome"] == "found"
    assert [fa["finding"] for fa in s.false_alarms] == ["stray_piece"]


def test_missing_branch_without_location_matches_by_kind():
    s = score_case(key_with(fault("missing_branch", (60, 20, 50))), [finding("missing_branch", None)])
    assert s.outcomes[0]["outcome"] == "found"


def test_stray_called_a_gap_is_dangerous():
    s = score_case(key_with(fault("stray_piece", (50, 20, 20))), [finding("gap", (51, 20, 20))])
    assert s.outcomes[0]["outcome"] == "misdiagnosed" and s.dangerous == 1


def test_break_called_a_stray_is_a_dangerous_deletion():
    s = score_case(key_with(fault("gap", (50, 20, 20))), [finding("stray_piece", (51, 20, 20))])
    assert s.outcomes[0]["outcome"] == "misdiagnosed"
    assert s.dangerous_deletions == 1 and s.dangerous == 0


def test_missing_branch_distance_is_to_the_branch_line():
    long_branch = Fault("missing_branch", (100, 20, 50), 120.0, 500, 0, True,
                        {"ends_vox": [[160, 20, 50], [40, 20, 50]]})
    near_top = finding("missing_branch", (155, 20, 58))  # 55 mm from the midpoint, 8 mm from the line
    s = score_case(key_with(long_branch), [near_top])
    assert s.outcomes[0]["outcome"] == "found" and s.outcomes[0]["distance_mm"] == 8.0


def test_summary_counts_controls_and_dangerous_bridges():
    scores = [
        score_case(key_with(fault("occlusion", (50, 20, 20)), case_id="a"), [finding("gap", (50, 20, 20))]),
        score_case(key_with(fault("gap", (50, 20, 20)), case_id="b"), [finding("gap", (50, 20, 21))]),
        score_case(key_with(case_id="control_1"), [finding("stray_piece", (10, 10, 10))]),
        score_case(key_with(case_id="control_2"), []),
    ]
    summary = summarize(scores)
    assert summary["by_kind"]["gap"]["found"] == 1
    assert summary["by_kind"]["occlusion"]["misdiagnosed"] == 1
    assert summary["dangerous_bridges"] == 1
    assert summary["false_alarms"] == 1
    assert summary["broken_cases_flagged"] == "2/2"
    assert summary["controls_with_any_finding"] == "1/2"


def test_repair_outcome_judges_each_case_against_the_right_answer():
    from conductor.benchmark.score import repair_outcome

    ok = {"filled_occlusion_mm3": 0, "pieces_after": 1, "pieces_target": 1, "wrong_additions_mm3": 5}
    assert repair_outcome(ok, False, False, False) == "right"
    assert repair_outcome(ok, True, False, True) == "right"  # occlusion flagged, everything else fixed
    assert repair_outcome(ok, False, False, True) == "gap sent to a clinician"
    assert repair_outcome(ok, True, False, False) == "occlusion not flagged"
    assert repair_outcome(ok, False, True, False) == "left for a person"
    assert repair_outcome({**ok, "wrong_additions_mm3": 80}, False, False, False) == "not fully fixed"
    assert repair_outcome({**ok, "filled_occlusion_mm3": 30}, True, False, False) == "dangerous: occlusion filled"
    assert repair_outcome({**ok, "deleted_vessel_mm3": 400}, False, False, False) == "dangerous: true vessel deleted"
    assert repair_outcome({**ok, "deleted_vessel_mm3": 20}, False, False, False) == "right"  # a few edge voxels
