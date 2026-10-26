from shapes import straight_vessel, t_vessel

from conductor.core.skeleton import analyze


def test_straight_vessel_has_two_tips_and_no_branches():
    g = analyze(straight_vessel())
    assert len(g.endpoints) == 2
    assert len(g.branch_points) == 0
    assert g.n_segments == 1
    assert g.terminal_segments() == [1]


def test_bifurcation_has_three_tips_and_three_segments():
    g = analyze(t_vessel())
    assert len(g.endpoints) == 3
    assert len(g.branch_points) >= 1
    assert g.n_segments == 3
    assert len(g.terminal_segments()) == 3
