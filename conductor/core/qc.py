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
   tip-to-tip line and compared with the vessel next to it: bright = a gap the model missed
   (bridge it); dark = the vessel may really be blocked
   (an occlusion: don't bridge, ask a clinician).
3. Missing paired branch (optional anatomy rule, e.g. the two common carotids). Paired vessels
   should reach about the same height on both sides of the body. If one side stops much lower,
   a branch is missing there; its likely position is the mirror image of the other side.

Fault names match conductor.benchmark so findings can be scored against answer keys.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree

from conductor.core.connectivity import label_pieces
from conductor.core.skeleton import analyze

ACTIONS = {
    "gap": "bridge",
    "occlusion": "do not bridge; ask a clinician",
    "stray_piece": "delete",
    "missing_branch": "add the missing branch",
}


@dataclass
class Finding:
    kind: str  # gap | occlusion | stray_piece | missing_branch
    location_vox: tuple[int, int, int] | None
    size_mm: float | None
    action: str
    evidence: dict = field(default_factory=dict)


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
               max_side_drop_mm=35.0, stray_max_mm3=300.0, dark_fraction=0.5,
               local_mm=15.0) -> QCReport:
    """Run all QC passes on a binary vessel mask. Returns a QCReport (findings in voxel coordinates).

    image: the CT (same shape), used to tell gaps from occlusions and fragments from strays.
    affine: voxel -> scanner mm matrix, needed for the anatomy rule (which way is up, left, right).
    paired_top_branches: apply the paired-branch rule (both sides should reach about the same height).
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
        if img is not None:
            hu = float(np.median(img[piece]))
            ref = _nearby_median(img, m & ~piece, piece, sp, local_mm + 10.0)
            ref = vessel_hu if ref is None else ref
            evidence.update(piece_median_hu=round(hu, 1), nearby_vessel_hu=round(ref, 1))
            is_stray = hu < dark_fraction * ref
        else:
            is_stray = volume <= stray_max_mm3
        if is_stray:
            center = np.round(ndimage.center_of_mass(piece)).astype(int) + lo
            diameter = (6 * volume / np.pi) ** (1 / 3)
            findings.append(Finding("stray_piece", _tup(center), round(diameter, 1),
                                    ACTIONS["stray_piece"], evidence))
        else:
            fragments.append(i)

    # 2. breaks between vessel fragments
    if len(fragments) > 1:
        findings += _breaks(m, labels, fragments, sp, img, dark_fraction, local_mm, lo)

    # 3. anatomy rule: paired branches reach about the same height
    if paired_top_branches and affine is not None:
        f = _missing_paired_branch(np.isin(labels, fragments), sp, affine,
                                   None if image is None else np.asarray(image), lo, max_side_drop_mm)
        if f is not None:
            findings.append(f)

    return QCReport(int(n), None if vessel_hu is None else round(vessel_hu, 1), findings)


def _breaks(m, labels, fragments, sp, img, dark_fraction, local_mm, lo) -> list[Finding]:
    """Join fragments tip to tip (minimum spanning tree); describe each jump."""
    graph = analyze(m)
    tip_owner = labels[tuple(graph.endpoints.T)] if len(graph.endpoints) else np.zeros(0, int)
    tips = {}
    for i in fragments:
        t = graph.endpoints[tip_owner == i]
        tips[i] = t if len(t) else np.round([ndimage.center_of_mass(labels == i)]).astype(int)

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

    k = len(fragments)
    dist = np.zeros((k, k))
    pairs = {}
    for a in range(k):
        for b in range(a + 1, k):
            fa, fb = fragments[a], fragments[b]
            options = [_tip_to_tip(tips[fa], outward[fa], tips[fb], outward[fb], sp)]
            # A stump may have no tip of its own (its end merged into a branch point), so a tip may
            # also land on the other piece's centerline, at 1.5x the cost of a clean tip-to-tip match.
            for (t, o, other), flip in (((tips[fa], outward[fa], skel_pts[fb]), False),
                                        ((tips[fb], outward[fb], skel_pts[fa]), True)):
                if len(other):
                    cost, p, q = _tip_to_centerline(t, o, other, sp)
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
        evidence = {"tip_distance_mm": round(tip_mm, 1)}
        kind = "gap"
        if img is not None:
            both = (labels == fragments[a]) | (labels == fragments[b])
            ref = _ball_median(img, both, [ea, eb], sp, local_mm)
            hu = _line_hu(img, m, ea, eb, sp)
            evidence.update(gap_median_hu=None if hu is None else round(hu, 1),
                            nearby_vessel_hu=None if ref is None else round(ref, 1))
            if hu is not None and ref is not None and hu < dark_fraction * ref:
                kind = "occlusion"
        center = np.round((ea + eb) / 2).astype(int) + lo
        out.append(Finding(kind, _tup(center), round(gap_mm, 1), ACTIONS[kind], evidence))
    return out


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
    return Finding("missing_branch", _tup(np.round(c).astype(int) + lo), None,
                   ACTIONS["missing_branch"], evidence)


def _tip_to_tip(ta, oa, tb, ob, sp):
    """Cheapest tip pair: distance x (3 - how much a faces b - how much b faces a). Returns (cost, tip a, tip b)."""
    jump = tb[None, :, :] * sp - ta[:, None, :] * sp  # (tips of a, tips of b, 3)
    d = np.linalg.norm(jump, axis=2)
    unit = jump / np.maximum(d, 1e-9)[..., None]
    facing_a = np.einsum("ijk,ik->ij", unit, oa)
    facing_b = np.einsum("ijk,jk->ij", -unit, ob)
    cost = d * (3.0 - facing_a - facing_b)  # = d when both tips point straight at each other
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    return float(cost[i, j]), ta[i], tb[j]


def _tip_to_centerline(tips, outward, centerline_pts, sp):
    """Cheapest jump from a tip to the nearest point of another piece's centerline. Returns (cost, tip, point)."""
    d, idx = cKDTree(centerline_pts * sp).query(tips * sp)
    jump = (centerline_pts[idx] - tips) * sp
    facing = np.einsum("ij,ij->i", jump / np.maximum(d, 1e-9)[:, None], outward)
    cost = d * (2.5 - facing)  # = 1.5 d when the tip points straight at the point
    i = int(np.argmin(cost))
    return float(cost[i]), tips[i], centerline_pts[idx[i]]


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
