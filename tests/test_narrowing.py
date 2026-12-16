"""A gap over a real narrowing (stenosis): the benchmark fault, and a bridge that keeps it narrow."""

import numpy as np
import pytest
from scipy import ndimage
from shapes import ct_like, straight_vessel

from conductor.benchmark import AnswerKey, make_case, true_reference
from conductor.benchmark.faults import add_narrowed_gap
from conductor.core import count_pieces
from conductor.core.cldice import centerline
from conductor.core.qc import check_mask
from conductor.core.repair import bridge, repair_and_verify

ISO = (1.0, 1.0, 1.0)


def _narrowed_case(seed=0, fraction=0.4):
    ref = straight_vessel(radius=4.0)
    ct = ct_like(ref)
    broken, img, f = add_narrowed_gap(ref, ct, ISO, 12.0, np.random.default_rng(seed), narrow_mm=5.0,
                                      narrow_fraction=fraction)
    return ref, ct, broken, img, f


def _tips(broken, f):
    """The centerline ends on each side of the gap."""
    pts = np.argwhere(centerline(broken))
    mid = f.center_vox[0]
    low, high = pts[pts[:, 0] < mid], pts[pts[:, 0] > mid]
    return low[np.argmax(low[:, 0])], high[np.argmin(high[:, 0])]


def _slab_radius(mask, x):
    """Radius (voxels) of a circle with the area of the mask's cross-section at slice x."""
    return float(np.sqrt(mask[x].sum() / np.pi))


def test_a_narrowed_gap_cuts_like_a_gap_and_narrows_the_truth_and_the_ct():
    ref, ct, broken, img, f = _narrowed_case()
    assert f.kind == "gap" and f.should_repair and f.pieces_delta == 1 and count_pieces(broken) == 2
    lost = np.zeros(ref.shape, bool)
    lost[tuple(np.asarray(f.details["narrowing"]["narrowed_vox"]).T)] = True
    assert lost.any() and not (lost & broken).any()  # the narrowing is all inside the gap
    x = f.center_vox[0]
    truth = ref & ~lost
    assert _slab_radius(truth, x) < 0.6 * _slab_radius(ref, x)  # the real lumen is narrow there
    assert np.median(img[lost]) < 100 < np.median(img[truth & (ref & ~broken)])  # dark wall, bright lumen
    assert np.array_equal(img[~ndimage.binary_dilation(ref, iterations=2)], ct[~ndimage.binary_dilation(ref, iterations=2)])


def test_make_case_keeps_the_narrowing_in_the_answer_key_in_full_volume_coordinates():
    ref = straight_vessel(radius=4.0)
    plan = [{"kind": "narrowed_gap", "length_mm": 12.0, "narrow_mm": 5.0, "narrow_fraction": 0.4}]
    broken, img, key = make_case(ref, ISO, plan, seed=1, image=ct_like(ref))
    key = AnswerKey.from_json(key.to_json())
    truth = true_reference(ref, key)
    vox = np.asarray(key.faults[0].details["narrowing"]["narrowed_vox"])
    assert len(vox) and ref[tuple(vox.T)].all() and not truth[tuple(vox.T)].any()
    assert (ref & ~truth).sum() == len(vox)


def test_a_bridge_sized_from_the_ct_keeps_a_real_narrowing_narrow():
    ref, _, broken, img, f = _narrowed_case()
    a, b = _tips(broken, f)
    x = f.center_vox[0]
    full, _ = bridge(broken, ISO, a, b)
    info = {}
    kept, _ = bridge(broken, ISO, a, b, info=info, image=img, ref_hu=350.0)
    assert _slab_radius(full, x) > 0.85 * _slab_radius(ref, x)  # without the CT: filled at full width
    lost = np.zeros(ref.shape, bool)
    lost[tuple(np.asarray(f.details["narrowing"]["narrowed_vox"]).T)] = True
    # with it, the narrowing stays (never narrower than the real lumen: one-station dips are smoothed out)
    assert _slab_radius(ref & ~lost, x) <= _slab_radius(kept, x) < 0.7 * _slab_radius(ref, x)
    assert info["ct_narrowest"] < 0.7 and info["narrowed_to_mm"] < info["target_radius_mm"]
    assert "narrowed" in info["width"]
    assert count_pieces(kept) == 1  # still one vessel


@pytest.mark.parametrize("sp", [1.0, 1.5])
def test_a_plain_bright_gap_is_still_filled_at_full_width_with_the_ct(sp):
    # 1.5 mm voxels along a grid axis: the measuring slabs fall between voxel planes half the time
    ref = straight_vessel(radius=4.0 / sp)
    broken = ref.copy()
    broken[44:56] = False
    f = type("F", (), {"center_vox": (50, 20, 20)})
    a, b = _tips(broken, f)
    info = {}
    with_ct, _ = bridge(broken, (sp,) * 3, a, b, info=info, image=ct_like(ref), ref_hu=350.0)
    without, _ = bridge(broken, (sp,) * 3, a, b)
    assert np.array_equal(with_ct, without)  # the CT never makes a plain gap thinner
    assert info["ct_narrowest"] >= 0.9 and "narrowed_to_mm" not in info


def test_the_standard_repair_keeps_a_narrowing_inside_a_bright_gap():
    ref = straight_vessel(radius=4.0)
    plan = [{"kind": "narrowed_gap", "length_mm": 12.0, "narrow_mm": 5.0, "narrow_fraction": 0.4}]
    broken, img, key = make_case(ref, ISO, plan, seed=1, image=ct_like(ref))
    report = check_mask(broken, ISO, image=img)
    assert [g.kind for g in report.findings] == ["gap"]  # bright: a gap, not an occlusion
    repaired, log = repair_and_verify(broken, ISO, report.findings, image=img)
    assert log.actions[0]["done"].startswith("bridged") and count_pieces(repaired) == 1
    lost = ref & ~true_reference(ref, key)
    assert (repaired & lost).sum() <= 0.25 * lost.sum()  # the narrowed-off lumen mostly stays out


def test_a_ct_width_that_reads_low_at_a_cut_end_is_not_trusted():
    # Where the vessel is known to be full width (right at the cut ends), a low reading means the path
    # cuts the vessel at an angle (e.g. a short gap at a branch origin), not that the vessel narrows.
    ref = straight_vessel(radius=4.0)
    broken = ref.copy()
    broken[44:56] = False
    f = type("F", (), {"center_vox": (50, 20, 20)})
    a, b = _tips(broken, f)
    img = ct_like(ref)
    img[a[0] - 2:a[0] + 3][ref[a[0] - 2:a[0] + 3] & (np.abs(np.indices(ref.shape)[1] - 20) > 1)[a[0] - 2:a[0] + 3]] = 40.0
    info = {}
    new, _ = bridge(broken, ISO, a, b, info=info, image=img, ref_hu=350.0)
    without, _ = bridge(broken, ISO, a, b)
    assert info["ct_narrowest"] < 0.7 and "not used" in info["ct_width"]
    assert np.array_equal(new, without)
