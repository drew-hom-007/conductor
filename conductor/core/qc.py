"""Quality control: find what is wrong with a vessel mask, without knowing the right answer.

Three passes, each based on numbers the agent (or a person) can check:

1. Pieces. The largest piece is the main tree. Every other piece is either a vessel fragment
   (contrast-filled like the vessel next to it: it belongs to the tree but got cut off) or a stray
   blob (the mask claims vessel where the CT is much darker than the nearby vessel). Without a CT,
   small pieces count as strays.
2. Breaks. Vessel fragments are joined tip to tip along their centerlines (a minimum spanning tree
   over centerline tips, preferring tips that point at each other). Tips are used, not the closest
   surfaces, because a cut-off fragment often runs right next to another vessel: the closest surface
   would point into that neighbour instead of across the break. The CT is sampled along each
   tip-to-tip line and compared with the vessel next to it (the brighter of the two sides, so a dim
   stretch on one side can't make a dark break look bright): bright = a gap the model missed
   (bridge it); dark = the vessel may really be blocked
   (an occlusion: don't bridge, ask a clinician).
3. Missing branch. With an anatomy map (e.g. TotalSegmentator) and a list of expected arteries:
   a stretch of an expected artery at least 20 mm long that the mask doesn't contain (and that
   doesn't sit between two pieces of the mask, which would be a break) is missing. Without one, an optional pairing rule (e.g. the two common carotids): paired vessels
   should reach about the same height on both sides of the body. If one side stops much lower,
   a branch is missing there; its likely position is the mirror image of the other side.

An anatomy map also sharpens passes 1 and 2: a piece mostly inside a vein or bone is a stray even if
it is bright (veins and arteries have the same HU), a piece inside an artery is a fragment, and where
the anatomy map sees artery inside a break the CT is sampled there instead of along a straight line.

Every finding lists its doubts: plain reasons the call could be wrong (a value close to a cutoff,
a decision made without the CT or the anatomy map, a long straight bridge). A finding without doubts
is "sure"; unsure findings are the ones to hand to an agent or a person. The doubt thresholds below
were set from reasoning before looking at how they score, not tuned on the benchmark.

Fault names match conductor.benchmark so findings can be scored against answer keys.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree

from conductor.core.anatomy import AnatomyMap
from conductor.core.connectivity import label_pieces
from conductor.core.skeleton import analyze

ACTIONS = {
    "gap": "bridge",
    "occlusion": "do not bridge; ask a clinician",
    "stray_piece": "delete",
    "missing_branch": "add the missing branch",
}

# Doubt thresholds (see the module docstring).
NEAR_CUTOFF = 0.15  # a brightness ratio within this of `dark_fraction` is too close to call
CLEAR_SHARE = 0.8  # an anatomy decision on a smaller share than this is not clear-cut
LONG_BREAK_MM = 15.0  # a straight bridge longer than this may cut a corner of a curving vessel
SHORT_MISSING_MM = 30.0  # a missing stretch shorter than this may be the anatomy map overreaching
FEW_SAMPLES = 0.5  # CT sampled on fewer anatomy voxels than this share of a full vessel in the break
SHORT_MIN_MM = 8.0  # a missing end stretch this long (but under 20 mm) needs more evidence to count:
SHORT_FILL = 0.3  # ...it must fill at least this share of the artery's own cross-section (not a sliver)
SHORT_BRIGHT = 0.7  # ...and the CT there must be at least this bright, as a share of the vessel


@dataclass
class Finding:
    kind: str  # gap | occlusion | stray_piece | missing_branch
    location_vox: tuple[int, int, int] | None
    size_mm: float | None
    action: str
    evidence: dict = field(default_factory=dict)
    doubts: list[str] = field(default_factory=list)  # empty = sure

    @property
    def sure(self) -> bool:
        return not self.doubts


@dataclass
class QCReport:
    n_pieces: int
    vessel_median_hu: float | None
    findings: list[Finding]

    def to_dict(self) -> dict:
        return {"n_pieces": self.n_pieces, "vessel_median_hu": self.vessel_median_hu,
                "findings": [asdict(f) for f in self.findings]}

    @classmethod
    def from_dict(cls, d: dict) -> QCReport:
        findings = [Finding(**{**f, "location_vox": None if f["location_vox"] is None
                               else tuple(f["location_vox"])}) for f in d["findings"]]
        return cls(d["n_pieces"], d["vessel_median_hu"], findings)


def check_mask(mask, spacing, image=None, affine=None, paired_top_branches=False,
               anatomy: AnatomyMap | None = None, expected_arteries=(),
               max_side_drop_mm=35.0, stray_max_mm3=300.0, dark_fraction=0.5,
               local_mm=15.0) -> QCReport:
    """Run all QC passes on a binary vessel mask. Returns a QCReport (findings in voxel coordinates).

    image: the CT (same shape), used to tell gaps from occlusions and fragments from strays.
    affine: voxel -> scanner mm matrix, needed for the pairing rule (which way is up, left, right).
    paired_top_branches: apply the pairing rule when no anatomy map covers `expected_arteries`.
    anatomy: label maps of the same CT (e.g. TotalSegmentator), see conductor.core.anatomy.
    expected_arteries: structure names in `anatomy` the mask should contain (e.g. both CCAs).
    dark_fraction: "dark" = below this fraction of the median HU of the vessel within `local_mm`.
    """
    full = np.asarray(mask) > 0
    sp = np.asarray(spacing, float)
    found = ndimage.find_objects(full.astype(np.uint8))
    if not found:
        return QCReport(0, None, [])
    box, lo = _padded_box(found[0], full.shape, pad=3)
    m = full[box]
    img = None if image is None else np.asarray(image)[box]
    anat = None if anatomy is None else AnatomyMap({t: a[box] for t, a in anatomy.maps.items()}, anatomy.names)

    labels, n = label_pieces(m)
    sizes = np.bincount(labels.ravel())[1:]
    main = int(np.argmax(sizes)) + 1
    vessel_hu = float(np.median(img[labels == main])) if img is not None else None
    findings: list[Finding] = []

    # 1. fragments vs stray blobs
    fragments = [main]
    for i in range(1, n + 1):
        if i == main:
            continue
        piece = labels == i
        volume = float(sizes[i - 1] * np.prod(sp))
        evidence = {"volume_mm3": round(volume, 1)}
        kinds = {}
        if anat is not None:
            where = anat.describe(piece, sp)
            kinds = where["share_by_kind"]
            evidence["anatomy"] = {"inside": dict(list(where["inside"].items())[:3]), "share_by_kind": kinds}
        not_artery = kinds.get("vein", 0) + kinds.get("bone", 0) + kinds.get("other", 0)
        doubts = []
        if not_artery >= 0.5 and kinds.get("artery", 0) < 0.2:
            is_stray = True  # inside a vein, bone or organ (e.g. the thyroid): not this artery, however bright
            evidence["decided_by"] = "anatomy"
            if not_artery < CLEAR_SHARE:
                doubts.append(f"only {not_artery:.0%} of it lies in non-artery tissue")
        elif kinds.get("artery", 0) >= 0.5:
            is_stray = False  # inside an artery: a cut-off piece of the tree
            evidence["decided_by"] = "anatomy"
        elif img is not None:
            hu = float(np.median(img[piece]))
            ref = _nearby_median(img, m & ~piece, piece, sp, local_mm + 10.0)
            ref = vessel_hu if ref is None else ref
            evidence.update(piece_median_hu=round(hu, 1), nearby_vessel_hu=round(ref, 1))
            is_stray = hu < dark_fraction * ref
            ratio = hu / ref if ref else 0.0
            if abs(ratio - dark_fraction) < NEAR_CUTOFF:
                doubts.append(f"brightness {ratio:.2f}x the nearby vessel, close to the {dark_fraction} cutoff")
            if kinds.get("artery", 0) >= 0.2:
                doubts.append(f"{kinds['artery']:.0%} of it lies in an artery on the anatomy map")
        else:
            is_stray = volume <= stray_max_mm3
            doubts.append("no CT: decided by size alone")
        if is_stray:
            center = np.round(ndimage.center_of_mass(piece)).astype(int) + lo
            diameter = (6 * volume / np.pi) ** (1 / 3)
            findings.append(Finding("stray_piece", _tup(center), round(diameter, 1),
                                    ACTIONS["stray_piece"], evidence, doubts))
        else:
            fragments.append(i)

    # 2. breaks between vessel fragments
    if len(fragments) > 1:
        artery = None if anat is None else anat.mask_of("artery")
        findings += _breaks(m, labels, fragments, sp, img, dark_fraction, local_mm, lo, artery, full.shape)

    # 3. missing branch: from the anatomy map if it has the expected arteries, else the pairing rule
    pieces_full = np.zeros(full.shape, np.int32)
    pieces_full[box] = np.where(np.isin(labels, fragments), labels, 0)
    covered = [n for n in expected_arteries if anatomy is not None and anatomy.structure(n) is not None]
    if covered:
        findings += _missing_from_anatomy(pieces_full, anatomy, covered, sp,
                                          image=None if image is None else np.asarray(image), vessel_hu=vessel_hu)
    elif paired_top_branches and affine is not None:
        f = _missing_paired_branch(np.isin(labels, fragments), sp, affine,
                                   None if image is None else np.asarray(image), lo, max_side_drop_mm)
        if f is not None:
            findings.append(f)

    return QCReport(int(n), None if vessel_hu is None else round(vessel_hu, 1), findings)


def _breaks(m, labels, fragments, sp, img, dark_fraction, local_mm, lo, artery=None,
            full_shape=None) -> list[Finding]:
    """Join fragments tip to tip (minimum spanning tree); describe each jump."""
    graph = analyze(m)
    tip_owner = labels[tuple(graph.endpoints.T)] if len(graph.endpoints) else np.zeros(0, int)
    tips = {}
    for i in fragments:
        t = graph.endpoints[tip_owner == i]
        if full_shape is not None and len(t):
            # Where the scan's field of view cuts a vessel, its end is the edge of the image, not a break.
            inside = t[~_at_border(t + lo, full_shape, sp)]
            if not len(inside):
                # Every end is at the image edge (its other end has no clean skeleton tip): use the
                # centerline point farthest from the edge ends, i.e. the far end of the piece.
                skel = np.argwhere(graph.skeleton & (labels == i))
                if len(skel):
                    far = cKDTree(t * sp).query(skel * sp)[0]
                    inside = skel[[int(np.argmax(far))]]
            t = inside if len(inside) else t
        tips[i] = t if len(t) else np.round([ndimage.center_of_mass(labels == i)]).astype(int)

    # With an anatomy map, a real break runs through artery; a jump to a neighbouring vessel crosses
    # other tissue. The share of the straight path outside mask + artery raises the cost (x1 to x3).
    path_ok = None if artery is None else m | ndimage.binary_dilation(artery)

    # Which way each tip points (out of its piece, along the centerline). Across a real break the two
    # tips face each other; two vessels ending side by side point the same way, not at each other.
    outward, skel_pts = {}, {}
    for i in fragments:
        skel_pts[i] = np.argwhere(graph.skeleton & (labels == i))
        skel = skel_pts[i] * sp
        dirs = []
        for t in tips[i] * sp:
            near = skel[np.linalg.norm(skel - t, axis=1) <= 6.0] if len(skel) else skel
            v = t - near.mean(axis=0) if len(near) > 1 else np.zeros(3)
            dirs.append(v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else v)
        outward[i] = np.array(dirs).reshape(-1, 3)

    # With an anatomy map: a stretch of artery outside the mask that touches two pieces is the missing
    # piece of vessel between them. It wins over a geometric jump (which, at a branch's origin, can land
    # on a neighbouring vessel), and the CT is sampled inside it.
    bridges = {} if artery is None else _anatomy_bridges(m, labels, fragments, artery, sp, skel_pts)

    k = len(fragments)
    dist = np.zeros((k, k))
    pairs = {}
    for a in range(k):
        for b in range(a + 1, k):
            fa, fb = fragments[a], fragments[b]
            if (fa, fb) in bridges:
                cost, ea, eb, _ = bridges[(fa, fb)]
                dist[a, b] = max(cost, 1e-6)
                pairs[(a, b)] = (ea, eb)
                continue
            options = [_tip_to_tip(tips[fa], outward[fa], tips[fb], outward[fb], sp, path_ok)]
            # A stump may have no tip of its own (its end merged into a branch point), so a tip may
            # also land on the other piece's centerline, at 1.5x the cost of a clean tip-to-tip match.
            for (t, o, other), flip in (((tips[fa], outward[fa], skel_pts[fb]), False),
                                        ((tips[fb], outward[fb], skel_pts[fa]), True)):
                if len(other):
                    cost, p, q = _tip_to_centerline(t, o, other, sp, path_ok)
                    options.append((cost, q, p) if flip else (cost, p, q))
            cost, ea, eb = min(options, key=lambda x: x[0])
            dist[a, b] = max(cost, 1e-6)  # 0 would mean "no edge" to the spanning tree
            pairs[(a, b)] = (ea, eb)
    mst = minimum_spanning_tree(dist).tocoo()

    radius = ndimage.distance_transform_edt(m, sampling=sp)
    out = []
    for a, b in zip(mst.row, mst.col):
        a, b = min(a, b), max(a, b)
        ea, eb = pairs[(a, b)]
        tip_mm = float(np.linalg.norm((ea - eb) * sp))
        gap_mm = max(tip_mm - radius[tuple(ea)] - radius[tuple(eb)], 0.0)
        evidence = {"tip_distance_mm": round(tip_mm, 1),
                    "tips_vox": [list(_tup(ea + lo)), list(_tup(eb + lo))]}
        kind = "gap"
        doubts = []
        in_gap = None
        bridge = bridges.get((fragments[a], fragments[b])) if artery is not None else None
        if bridge is not None:  # the anatomy map's missing piece of artery between the two pieces
            in_gap = bridge[3]
            evidence["anatomy_artery_voxels_in_gap"] = int(len(in_gap))
            evidence["joined_by"] = "anatomy artery between the pieces"
        elif artery is not None:  # artery the anatomy map sees inside the break, outside the mask
            mid = (ea + eb) / 2
            pts = np.argwhere(artery & ~m)
            if len(pts):
                near = np.linalg.norm((pts - mid) * sp, axis=1) <= tip_mm / 2 + 1.0
                in_gap = pts[near]
            evidence["anatomy_artery_voxels_in_gap"] = 0 if in_gap is None else int(len(in_gap))
        if img is not None:
            # Compare with the brighter side: a dim stretch of vessel on one side (a thin or poorly filled
            # segment) must not make a dark break look bright by pulling the reference down.
            sides = [_ball_median(img, labels == fragments[i], [e], sp, local_mm) for i, e in ((a, ea), (b, eb))]
            sides = [v for v in sides if v is not None]
            ref = max(sides) if sides else None
            evidence["vessel_hu_each_side"] = [round(v, 1) for v in sides]
            if in_gap is not None and len(in_gap) >= 3:
                hu = float(np.median(img[tuple(in_gap.T)]))  # follows the vessel, even if it curves
                evidence["gap_hu_sampled"] = "anatomy artery in the gap"
            else:
                hu = _line_hu(img, m, ea, eb, sp)
                evidence["gap_hu_sampled"] = "straight line between tips"
            evidence.update(gap_median_hu=None if hu is None else round(hu, 1),
                            nearby_vessel_hu=None if ref is None else round(ref, 1))
            if hu is not None and ref is not None and hu < dark_fraction * ref:
                kind = "occlusion"
            if hu is None or not ref:
                doubts.append("could not compare the CT in the break with the vessel")
            elif abs(hu / ref - dark_fraction) < NEAR_CUTOFF:
                doubts.append(f"brightness in the break {hu / ref:.2f}x the vessel, close to the "
                              f"{dark_fraction} cutoff between gap and occlusion")
            if evidence["gap_hu_sampled"] == "anatomy artery in the gap":
                r = (radius[tuple(ea)] + radius[tuple(eb)]) / 2  # vessel radius at the two ends
                full = np.pi * r ** 2 * max(gap_mm, float(sp.max())) / float(np.prod(sp))
                if len(in_gap) < FEW_SAMPLES * full:
                    doubts.append(f"CT sampled on only {len(in_gap)} anatomy voxels; a full vessel in the "
                                  f"break would have about {full:.0f} (the map may sit off the vessel)")
            if evidence["gap_hu_sampled"] == "straight line between tips" and tip_mm > LONG_BREAK_MM:
                doubts.append(f"CT sampled on a straight {tip_mm:.0f} mm line; a curving vessel may leave it")
        else:
            doubts.append("no CT: a gap and an occlusion can't be told apart")
        if kind == "gap" and tip_mm > LONG_BREAK_MM:
            doubts.append(f"long break ({tip_mm:.0f} mm between tips): a straight bridge may cut a corner")
        center = np.round((ea + eb) / 2).astype(int) + lo
        out.append(Finding(kind, _tup(center), round(gap_mm, 1), ACTIONS[kind], evidence, doubts))
    return out


def _missing_from_anatomy(pieces, anatomy, names, sp, min_length_mm=20.0, image=None, vessel_hu=None,
                          short_min_mm=SHORT_MIN_MM) -> list[Finding]:
    """Stretches of expected arteries that the anatomy map sees but the mask doesn't contain.

    A stretch of at least `min_length_mm` counts on the map's word. A shorter one at the end of the vessel
    (at least `short_min_mm`, touching at most one fragment) counts only with more evidence, since the map
    may reach a little past the vessel: it must be a real piece of artery, not a sliver (at least SHORT_FILL
    of the artery's own cross-section), and the CT must show contrast there (at least SHORT_BRIGHT of the
    vessel). It is always reported as unsure. This catches a branch cut short at its tip.

    `pieces`: the vessel fragments, labelled. A stretch that touches two different fragments is the break
    between them (reported as a gap or occlusion), not a missing branch."""
    vessel = pieces > 0
    near_mask = ndimage.binary_dilation(vessel, iterations=2)
    out = []
    for name in names:
        s = anatomy.structure(name)
        covered = float((s & near_mask).sum() / s.sum())
        comps, n = ndimage.label(s & ~near_mask)
        order = np.argsort(np.bincount(comps.ravel())[1:])[::-1] + 1  # largest first; one per artery
        found = None
        for c in order:
            stretch = comps == c
            length = _extent_mm(stretch, sp)
            if length < min_length_mm:
                break
            touching = np.unique(pieces[ndimage.binary_dilation(stretch, iterations=3) & vessel])
            if len(touching) < 2:
                found = stretch, length, {}
                break
        if found is None and image is not None and vessel_hu:
            found = _short_missing(s, comps, order, pieces, vessel, sp, image, vessel_hu, short_min_mm,
                                   min_length_mm)
        if found is None:
            continue
        biggest, length, extra = found
        center = np.round(ndimage.center_of_mass(biggest)).astype(int)
        doubts = ([f"only {length:.0f} mm missing: the anatomy map may reach further than the vessel"]
                  if length < SHORT_MISSING_MM else [])
        out.append(Finding("missing_branch", _tup(center), round(length, 1), ACTIONS["missing_branch"],
                           {"structure": name, "share_in_mask": round(covered, 2),
                            "missing_length_mm": round(length, 1), "decided_by": "anatomy", **extra}, doubts))
    return out


def _short_missing(s, comps, order, pieces, vessel, sp, image, vessel_hu, short_min_mm, max_mm):
    """The largest short end stretch with enough evidence (see _missing_from_anatomy), or None."""
    area_per_mm = float(s.sum() * np.prod(sp)) / max(_extent_mm(s, sp), 1e-9)  # the artery's cross-section
    for c in order:
        stretch = comps == c
        length = _extent_mm(stretch, sp)
        if length >= max_mm or length < short_min_mm:
            continue
        touching = set(np.unique(pieces[ndimage.binary_dilation(stretch, iterations=3) & vessel])) - {0}
        if len(touching) >= 2:
            continue
        fill = float(stretch.sum() * np.prod(sp)) / length / area_per_mm
        bright = float(np.median(image[stretch])) / vessel_hu
        if fill >= SHORT_FILL and bright >= SHORT_BRIGHT:
            return stretch, length, {"short_stretch": {"fill": round(fill, 2), "ct_vs_vessel": round(bright, 2)}}
    return None


def _extent_mm(region, sp) -> float:
    pts = np.argwhere(region) * sp
    return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))


def _missing_paired_branch(vessel, sp, affine, image, lo, max_drop_mm) -> Finding | None:
    """Compare how high the vessel reaches on each side of the body's midline."""
    hf = int(np.argmax(np.abs(affine[2, :3])))  # array axis closest to head-foot
    lr = int(np.argmax(np.abs(affine[0, :3])))  # array axis closest to left-right
    up = np.sign(affine[2, hf])
    coords = np.argwhere(vessel)
    height = coords[:, hf] * sp[hf] * up  # larger = closer to the head

    midline, midline_from = None, "vessel extent"
    if image is not None:
        top = int(coords[np.argmax(height)][hf] + lo[hf])
        midline, midline_from = _body_midline(image, hf, lr, top, -int(up), sp)
        if midline is not None:
            midline -= lo[lr]
    if midline is None:
        midline = (coords[:, lr].min() + coords[:, lr].max()) / 2

    low_side = coords[:, lr] < midline
    top_low = height[low_side].max() if low_side.any() else height.min()
    top_high = height[~low_side].max() if (~low_side).any() else height.min()
    drop = abs(top_low - top_high)
    if drop <= max_drop_mm:
        return None

    # Low-index side is the patient's right when the affine's x increases with the index (RAS).
    names = ("right", "left") if affine[0, lr] > 0 else ("left", "right")
    missing_on_low = top_low < top_high
    present = coords[(low_side if not missing_on_low else ~low_side) & (height >= min(top_low, top_high))]
    c = present.mean(axis=0)
    c[lr] = 2 * midline - c[lr]
    evidence = {"missing_side": names[0] if missing_on_low else names[1],
                "height_difference_mm": round(float(drop), 1),
                "midline_index": round(float(midline + lo[lr]), 1), "midline_from": midline_from}
    doubts = ["no anatomy map: the position is mirrored from the other side"]
    if midline_from != "airway":
        doubts.append(f"body midline taken from the {midline_from}, not the airway")
    return Finding("missing_branch", _tup(np.round(c).astype(int) + lo), None,
                   ACTIONS["missing_branch"], evidence, doubts)


def _anatomy_bridges(m, labels, fragments, artery, sp, skel_pts, min_voxels=3):
    """Uncovered anatomy-map artery that touches exactly two pieces: {(piece a, piece b): (cost, end a, end b, voxels)}.

    The ends are each piece's centerline points closest to the stretch (so a bridge built between them is
    as wide as the vessel, not a thin thread from the wall); the cost is 0.9 x their distance, so the
    anatomy's own route is preferred over a geometric jump of the same length. If several stretches join
    the same two pieces, the largest is kept.
    """
    comps, n = ndimage.label(artery & ~m)
    if n == 0:
        return {}
    keep = set(fragments)
    touch_zone = ndimage.binary_dilation(comps > 0, iterations=2) & m
    out = {}
    for c, sl in enumerate(ndimage.find_objects(comps), 1):
        if sl is None:
            continue
        box = tuple(slice(max(x.start - 3, 0), x.stop + 3) for x in sl)
        part = comps[box] == c
        if part.sum() < min_voxels:
            continue
        ring = ndimage.binary_dilation(part, iterations=2) & touch_zone[box]
        touched = sorted(set(np.unique(labels[box][ring])) & keep)
        if len(touched) != 2:
            continue
        offset = np.array([x.start for x in box])
        voxels = np.argwhere(part) + offset
        ends = []
        tree = cKDTree(voxels * sp)
        for piece in touched:
            pts = skel_pts.get(piece)
            if pts is None or not len(pts):
                pts = np.argwhere(ring & (labels[box] == piece)) + offset
            d, _ = tree.query(pts * sp)
            ends.append(pts[int(np.argmin(d))])
        cost = 0.9 * max(float(np.linalg.norm((ends[0] - ends[1]) * sp)), float(sp.max()))
        key = (touched[0], touched[1])
        if key not in out or len(voxels) > len(out[key][3]):
            out[key] = (cost, ends[0], ends[1], voxels)
    return out


def _tip_to_tip(ta, oa, tb, ob, sp, path_ok=None):
    """Cheapest tip pair: distance x (3 - how much a faces b - how much b faces a). Returns (cost, tip a, tip b)."""
    jump = tb[None, :, :] * sp - ta[:, None, :] * sp  # (tips of a, tips of b, 3)
    d = np.linalg.norm(jump, axis=2)
    unit = jump / np.maximum(d, 1e-9)[..., None]
    facing_a = np.einsum("ijk,ik->ij", unit, oa)
    facing_b = np.einsum("ijk,jk->ij", -unit, ob)
    cost = d * (3.0 - facing_a - facing_b)  # = d when both tips point straight at each other
    if path_ok is not None:
        for i, j in np.ndindex(cost.shape):
            cost[i, j] *= 1.0 + 2.0 * _off_path(ta[i], tb[j], path_ok, sp)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    return float(cost[i, j]), ta[i], tb[j]


def _tip_to_centerline(tips, outward, centerline_pts, sp, path_ok=None, search_mm=15.0):
    """Cheapest jump from a tip to a point of another piece's centerline. Returns (cost, tip, point).

    Without `path_ok` the nearest point is taken; with it, every point up to `search_mm` beyond the
    nearest one is scored, so a slightly farther point on the right vessel can win over a nearer one
    on a neighbouring vessel.
    """
    tree = cKDTree(centerline_pts * sp)
    best = (np.inf, None, None)
    for t, o in zip(tips, outward):
        d0, i0 = tree.query(t * sp)
        cand = tree.query_ball_point(t * sp, d0 + search_mm) if path_ok is not None else [i0]
        for k in cand:
            jump = (centerline_pts[k] - t) * sp
            d = float(np.linalg.norm(jump))
            cost = d * (2.5 - float(jump @ o) / max(d, 1e-9))  # = 1.5 d when the tip points straight at it
            if path_ok is not None:
                cost *= 1.0 + 2.0 * _off_path(t, centerline_pts[k], path_ok, sp)
            if cost < best[0]:
                best = (cost, t, centerline_pts[k])
    return float(best[0]), best[1], best[2]


def _off_path(a, b, ok, sp):
    """Share of the straight line a -> b that runs outside `ok` (0 = all inside, 1 = all outside)."""
    length = float(np.linalg.norm((b - a) * sp))
    t = np.linspace(0.0, 1.0, max(int(np.ceil(length / 0.5)) + 1, 2))
    vox = np.round(a + t[:, None] * (b - a)).astype(int)
    return float(1.0 - ok[tuple(vox.T)].mean())


def _at_border(vox, shape, sp, margin_mm=5.0):
    """Which voxels lie within `margin_mm` of the image edge."""
    vox = np.atleast_2d(vox)
    margin = np.ceil(margin_mm / np.asarray(sp))
    return ((vox <= margin) | (vox >= np.asarray(shape) - 1 - margin)).any(axis=1)


def _body_midline(image, hf, lr, top, down, sp, slab_mm=30.0, min_air=20):
    """Left-right midline of the neck, as a full-volume index along `lr`. Returns (index, method).

    First choice: the airway (trachea / pharynx = air enclosed by the body) in a slab just below
    `top`; it runs down the middle of the neck. Second: the body's left-right extent, but only if
    it doesn't touch the image edges (otherwise it is just the middle of the image). Else None.
    """
    lr2 = lr if lr < hf else lr - 1  # left-right axis within a 2D slice
    n = int(np.ceil(slab_mm / sp[hf]))
    cols_air, extents = [], []
    for k in range(n):
        idx = top + down * k
        if not 0 <= idx < image.shape[hf]:
            break
        sl = [slice(None)] * 3
        sl[hf] = idx
        img = image[tuple(sl)]
        body = img > -300
        air = ndimage.binary_fill_holes(body) & ~body & (img < -500)
        cols_air.append(np.argwhere(air)[:, lr2])
        cols = np.nonzero(body.any(axis=1 - lr2))[0]
        if len(cols):
            extents.append((cols[0], cols[-1]))
    air = np.concatenate(cols_air) if cols_air else np.zeros(0)
    if len(air) >= min_air:
        return float(np.median(air)), "airway"
    width = image.shape[lr]
    inside = [(a + b) / 2 for a, b in extents if a > 0 and b < width - 1]
    if inside:
        return float(np.median(inside)), "body outline"
    return None, "vessel extent"


def _nearby_median(img, others, piece, sp, mm):
    """Median CT of `others` voxels within `mm` of `piece` (None if there are none)."""
    d = ndimage.distance_transform_edt(~piece, sampling=sp)
    near = others & (d <= mm)
    return float(np.median(img[near])) if near.any() else None


def _ball_median(img, sel, centers, sp, mm):
    """Median CT of `sel` voxels within `mm` of any of the centers (None if there are none)."""
    pts = np.argwhere(sel)
    if not len(pts):
        return None
    near = np.zeros(len(pts), bool)
    for c in centers:
        near |= np.linalg.norm((pts - c) * sp, axis=1) <= mm
    return float(np.median(img[tuple(pts[near].T)])) if near.any() else None


def _line_hu(img, m, a, b, sp):
    """Median CT value along the straight line a -> b, only where the mask is empty (the break itself)."""
    length = float(np.linalg.norm((b - a) * sp))
    t = np.linspace(0.0, 1.0, max(int(np.ceil(length / 0.5)) + 1, 2))
    vox = np.unique(np.round(a + t[:, None] * (b - a)).astype(int), axis=0)
    vox = vox[~m[tuple(vox.T)]]
    return float(np.median(img[tuple(vox.T)])) if len(vox) else None


def _padded_box(sl, shape, pad):
    lo = np.array([max(s.start - pad, 0) for s in sl])
    hi = [min(s.stop + pad, n) for s, n in zip(sl, shape)]
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)), lo


def _tup(v):
    return tuple(int(x) for x in v)
