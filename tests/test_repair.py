import numpy as np
from shapes import capsule, ct_like, straight_vessel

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
    assert sorted(a["done"] for a in log.actions) == ["bridged (straight)", "deleted piece"]  # no map: straight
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


def test_a_straight_bridge_is_as_wide_as_the_vessel_not_its_tapered_cut_end():
    import numpy as np
    from shapes import capsule

    from conductor.core.cldice import centerline
    from conductor.core.repair import bridge, end_radius

    for sp, radius in ((1.0, 3.0), (1.5, 3.0), (1.5, 4.5)):
        shape = (int(100 / sp), int(40 / sp), int(40 / sp))
        c = shape[1] // 2
        ref = capsule(shape, (5, c, c), (shape[0] - 6, c, c), radius / sp)
        broken = ref.copy()
        mid, g = shape[0] // 2, int(round(5 / sp))
        broken[mid - g:mid + g] = False
        pts = np.argwhere(centerline(broken))
        low, high = pts[pts[:, 0] < mid - g], pts[pts[:, 0] >= mid + g]
        a, b = low[np.argmax(low[:, 0])], high[np.argmin(high[:, 0])]
        assert abs(end_radius(broken, (sp,) * 3, a) - radius) <= 0.5 * sp
        new, _ = bridge(broken, (sp,) * 3, a, b)
        removed = ref & ~broken
        assert (new & removed).sum() >= 0.95 * removed.sum()  # the gap is filled at full width
        assert not (new & ~ref).any()  # and nothing spills outside the vessel


def test_a_bridge_across_a_diagonal_vessel_is_as_wide_as_the_vessel():
    import numpy as np
    from shapes import capsule

    from conductor.core.centerline_tree import BRIDGED, extract_tree
    from conductor.core.cldice import centerline
    from conductor.core.repair import bridge

    sp = (1.5, 1.5, 1.5)
    shape = (70, 70, 70)
    p0, p1 = np.array([8, 10, 12]), np.array([60, 55, 58])
    ref = capsule(shape, p0, p1, 4.5 / 1.5)  # runs at an angle to every grid axis
    u = (p1 - p0) / np.linalg.norm(p1 - p0)
    along = (np.indices(shape).reshape(3, -1).T - p0) @ u
    length = np.linalg.norm(p1 - p0)
    gap = ((along > 0.45 * length) & (along < 0.55 * length)).reshape(shape)
    broken = ref & ~gap  # a slab cut across the vessel
    skel = np.argwhere(centerline(broken))
    s_along = (skel - p0) @ u
    a = skel[s_along < 0.45 * length][np.argmax(s_along[s_along < 0.45 * length])]
    b = skel[s_along > 0.55 * length][np.argmin(s_along[s_along > 0.55 * length])]
    from scipy import ndimage

    _, ref_rad, _ = extract_tree(ref, sp).points()

    def bridged_radius(new):
        _, rad, tags = extract_tree(new, sp, added=new & ~broken).points()
        return np.median(rad[[t == BRIDGED for t in tags]])

    # With the vessel's place known (an anatomy map), the bridge is widened to the vessel's width.
    info = {}
    wide, _ = bridge(broken, sp, a, b, allowed=ndimage.binary_dilation(ref), info=info)
    assert abs(bridged_radius(wide) - np.median(ref_rad)) <= 0.25 * 1.5 and info["width"] == "as wide as the vessel"
    assert not (wide & ~ndimage.binary_dilation(ref)).any()
    # Without it, the bridge is not widened, and says it may be thin.
    info = {}
    narrow, _ = bridge(broken, sp, a, b, info=info)
    assert bridged_radius(narrow) <= bridged_radius(wide) and info["width"].startswith("no anatomy map")


def test_widening_stops_where_the_bridge_would_leave_the_artery():
    import numpy as np
    from scipy import ndimage
    from shapes import capsule

    from conductor.core.repair import bridge

    sp = (1.0, 1.0, 1.0)
    shape = (80, 40, 60)
    bend = capsule(shape, (5, 20, 15), (40, 20, 30), 3.0) | capsule(shape, (40, 20, 30), (75, 20, 15), 3.0)
    broken = bend.copy()
    broken[30:50] = False  # the cut takes the bend: a straight bridge cuts the corner
    allowed = ndimage.binary_dilation(bend)
    info = {}
    new, _ = bridge(broken, sp, np.array([29, 20, 26]), np.array([50, 20, 26]), allowed=allowed, info=info)
    plain, _ = bridge(broken, sp, np.array([29, 20, 26]), np.array([50, 20, 26]), radius_mm=4.0)
    assert (new & ~allowed).sum() < (plain & ~allowed).sum()


def test_with_an_anatomy_map_a_gap_on_a_bend_is_filled_along_the_artery():
    import numpy as np
    from shapes import capsule, ct_like

    from conductor.core.anatomy import AnatomyMap
    from conductor.core.qc import check_mask
    from conductor.core.repair import repair_and_verify

    sp = (1.0, 1.0, 1.0)
    shape = (80, 40, 60)
    bend = capsule(shape, (5, 20, 15), (40, 20, 30), 3.0) | capsule(shape, (40, 20, 30), (75, 20, 15), 3.0)
    broken = bend.copy()
    broken[34:46] = False  # the gap takes the bend: a straight tube would cut the corner
    anatomy = AnatomyMap({"t": bend.astype(np.int16)}, {"t": {1: "common_carotid_artery_left"}})
    findings = check_mask(broken, sp, image=ct_like(bend), anatomy=anatomy).findings
    repaired, log = repair_and_verify(broken, sp, findings, image=ct_like(bend), anatomy=anatomy)
    assert [a["done"] for a in log.actions] == ["bridged (anatomy)"]
    removed = bend & ~broken
    assert (repaired & removed).sum() >= 0.95 * removed.sum() and not (repaired & ~bend).any()


def _half_dark_gap(dim):
    """A gap whose CT is darkened to `dim` of the vessel's contrast: QC calls it an unsure gap."""
    ref = straight_vessel()
    broken = ref.copy()
    broken[46:54] = False
    ct = ct_like(ref)
    gap = ref & ~broken
    ct[gap] = 40 + (ct[gap] - 40) * dim
    return ref, broken, ct


def test_an_unsure_half_dark_gap_is_not_bridged_by_the_standard_repair_but_queued():
    for dim in (0.45, 0.55):  # 0.52x and 0.61x the vessel: what a faint occlusion looks like
        ref, broken, ct = _half_dark_gap(dim)
        [f] = check_mask(broken, ISO, image=ct).findings
        assert f.kind == "gap" and not f.sure
        repaired, log = repair_and_verify(broken, ISO, [f], image=ct)
        assert np.array_equal(repaired, broken)
        done = log.actions[0]["done"]
        assert "queued" in done and "in between" in done
        assert "occlusion" not in done  # counted as left for a person, not as sent to a clinician
        assert log.actions[0]["ct_profile"]["median"] < 0.7


def test_an_unsure_but_clearly_bright_gap_is_still_bridged():
    ref = straight_vessel()
    broken = ref.copy()
    broken[30:62] = False  # long: unsure ("a straight bridge may cut a corner"), but the CT is bright
    ct = ct_like(ref)
    [f] = check_mask(broken, ISO, image=ct).findings
    assert f.kind == "gap" and not f.sure
    repaired, log = repair_and_verify(broken, ISO, [f], image=ct)
    assert log.actions[0]["done"] == "bridged (straight)" and log.actions[0]["ct_profile"]["median"] >= 0.7
    assert count_pieces(repaired) == 1


def test_without_a_ct_an_unsure_gap_is_queued():
    ref, broken, ct = _half_dark_gap(1.0)
    [f] = check_mask(broken, ISO).findings  # no CT: a gap and an occlusion can't be told apart
    assert not f.sure
    repaired, log = repair_and_verify(broken, ISO, [f])
    assert np.array_equal(repaired, broken) and "queued" in log.actions[0]["done"]


def _gap_with_map(dim=1.0, shift=5):
    """A long unsure gap on a straight vessel whose anatomy map runs outside the lumen for 10 mm of it.

    The CT inside the true gap is darkened to `dim` of the vessel's contrast (1.0: a real gap).
    """
    from conductor.core.anatomy import AnatomyMap

    ref = straight_vessel()
    broken = ref.copy()
    broken[30:62] = False
    art = ref.copy()
    art[40:50] = False
    art[40:50] |= capsule(ref.shape, (40, 20 + shift, 20), (49, 20 + shift, 20), 3.0)[40:50]
    ct = ct_like(ref)
    gap = ref & ~broken
    ct[gap] = 40 + (ct[gap] - 40) * dim
    anatomy = AnatomyMap({"t": art.astype(np.int16)}, {"t": {1: "common_carotid_artery_left"}})
    return ref, broken, ct, anatomy


def test_a_dark_stretch_on_the_anatomy_path_but_a_bright_straight_line_is_bridged_straight():
    ref, broken, ct, anatomy = _gap_with_map(dim=1.0)
    [f] = check_mask(broken, ISO, image=ct, anatomy=anatomy).findings
    assert f.kind == "gap" and not f.sure
    repaired, log = repair_and_verify(broken, ISO, [f], image=ct, anatomy=anatomy)
    a = log.actions[0]
    assert a["done"].startswith("bridged (straight") and "occlusion" not in a["done"]
    assert a["anatomy_ct_profile"]["darkest"] < 0.5 and a["ct_profile"]["darkest"] >= 0.5
    assert count_pieces(repaired) == 1
    assert (repaired & ~ref).sum() < 0.1 * (repaired & ~broken).sum()  # the straight bridge stays in the vessel


def test_a_half_dark_gap_dark_along_both_paths_is_still_queued():
    for dim in (0.45, 0.55):
        ref, broken, ct, anatomy = _gap_with_map(dim=dim)
        findings = [f for f in check_mask(broken, ISO, image=ct, anatomy=anatomy).findings if f.kind == "gap"]
        assert findings  # QC reads it as an unsure gap, so it reaches the brightness rule
        repaired, log = repair_and_verify(broken, ISO, findings, image=ct, anatomy=anatomy)
        assert np.array_equal(repaired, broken)
        assert all("queued" in a["done"] for a in log.actions if a["finding"] == "gap")
