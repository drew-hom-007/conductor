import numpy as np
import pytest
from skimage.measure import label

from conductor.benchmark.stats import fmt_count, mean_ci, proportion_ci
from conductor.core.topology import betti0, ccdice


def _tube(shape=(10, 10, 40)):
    m = np.zeros(shape, bool)
    m[4:6, 4:6, 2:38] = True
    return m


def _reference_ccdice(y_pred, y_true, alpha=0.5):
    """The authors' algorithm (github.com/PierreRouge/ccDice), written with the same loops, for checking."""
    lp, n_p = label(y_pred, return_num=True)
    lt, n_t = label(y_true, return_num=True)
    lt[lt != 0] += n_p
    s, idx = [], []
    for a in range(1, n_p + 1):
        for b in range(n_p + 1, n_p + n_t + 1):
            y1, y2 = lp == a, lt == b
            s += [np.sum(y1 & y2) / np.sum(y1), np.sum(y1 & y2) / np.sum(y2)]
            idx += [(a, b), (b, a)]
    order = np.argsort(-np.array(s), kind="stable")
    left, right, tp = [], [], 0
    for i in order:
        if s[i] < alpha:
            break
        x, y = idx[i]
        if x not in left and y not in right:
            left.append(x), right.append(y)
            tp += 1
    return tp / (n_p + n_t)


def test_same_mask_scores_one():
    m = _tube()
    assert ccdice(m, m) == 1.0
    assert betti0(m) == 1


def test_a_vessel_broken_in_three_scores_a_quarter():
    ref = _tube()
    broken = ref.copy()
    broken[:, :, 14:16] = False
    broken[:, :, 26:28] = False
    assert betti0(broken) == 3
    assert ccdice(broken, ref) == pytest.approx(1 / 4)


def test_a_stray_piece_counts_as_an_unpaired_piece():
    ref = _tube()
    pred = ref.copy()
    pred[0:2, 0:2, 0:2] = True  # a blob that touches nothing in the reference
    assert ccdice(pred, ref) == pytest.approx(2 / 3)


def test_empty_masks():
    empty = np.zeros((5, 5, 5), bool)
    assert ccdice(empty, empty) == 1.0
    assert ccdice(empty, _tube((5, 5, 40))) == 0.0
    assert betti0(empty) == 0


def test_matches_the_authors_algorithm_on_random_masks():
    rng = np.random.default_rng(3)
    for _ in range(25):
        a = rng.random((8, 8, 8)) > 0.75
        b = (a ^ (rng.random((8, 8, 8)) > 0.9)) & (rng.random((8, 8, 8)) > 0.05)
        assert ccdice(a, b) == pytest.approx(_reference_ccdice(a, b))


def test_zero_of_52_has_an_upper_range_near_seven_percent():
    low, high = proportion_ci(0, 52)
    assert low == 0.0 and high == pytest.approx(0.0685, abs=0.001)
    assert proportion_ci(52, 52)[1] == 1.0
    assert fmt_count(48, 52).startswith("48 of 52 (92%, 95% range")


def test_bootstrap_range_is_repeatable_and_contains_the_mean():
    vals = [0.9, 1.0, 0.95, 1.0, 0.5, 1.0]
    m, low, high = mean_ci(vals)
    assert (m, low, high) == mean_ci(vals)
    assert low <= m <= high


def test_fresh_summary_combines_sets(tmp_path, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fs", "examples/public_demo/fresh_summary.py")
    fs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fs)
    cols = ["case_id", "variant", "filled_occlusion_mm3", "outcome", "ccdice_before", "ccdice_after",
            "betti0_before", "betti0_after", "betti0_target"]
    for name, outcomes in (("setA", ["right", "right"]), ("setB", ["right", "left for a person"])):
        d = tmp_path / name / "runs" / "r" / "repaired"
        d.mkdir(parents=True)
        with open(d / "repair_scores.csv", "w") as f:
            f.write(",".join(cols) + "\n")
            for i, o in enumerate(outcomes):
                f.write(f"case_{i},faint_occlusion+gap,0,{o},0.5,1.0,2,1,1\n")
    fs.main("r", [tmp_path / "setA", tmp_path / "setB"])
    out = capsys.readouterr().out
    assert "right            3 of 4" in out
    assert "occlusions filled 0 of 4" in out
    assert "setA: 2/2  setB: 1/2" in out
