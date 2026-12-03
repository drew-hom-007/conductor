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
