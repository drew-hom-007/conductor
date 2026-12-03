"""CFD-ready surface of a vessel mask: a closed triangle surface with flat, named ends, checked.

    surf = build_surface(mask, spacing, tree, affine=affine, added=repaired & ~original)
    surf.checks; write_surface(surf, "out/case")   # case.stl, case_wall.stl, case_inlet.stl, case_outlet_*.stl,
                                                   # case.vtp (FaceID, Bridged), case_mesh.json

A flow solver (ANSYS Fluent/CFX, OpenFOAM, SimVascular) needs more than a mask: one closed surface, the
vessel ends cut flat across the vessel, and each end a separate named face so inflow and outflow can be set
there. This module makes that surface from the mask and its centerline tree (core.centerline_tree):

1. Where to cut. Every open end of the tree (a node with one segment) is cut `cut_mm` inside its tip, across the vessel
   (perpendicular to the centerline). An end thinner than `min_outlet_d_mm` is moved back, up to
   `back_mm`, until it is wide enough. The cut only removes vessel that belongs to that end (nearest
   centerline segment), so a neighbouring vessel passing close by is not cut too.
   A tip tagged "possible_occlusion" is NOT cut: the vessel is left closed there (a wall, no outflow),
   because nothing downstream may assume flow through it. Pieces not joined to the main tree (e.g. the
   vessel beyond an open occlusion) are left out and reported.
2. The surface. The mask's signed distance (mm, + inside) is smoothed (Gaussian, `sigma_mm`) and resampled
   on a finer grid (`grid_mm`); each cut is the plane's own distance, taken where it is smaller
   (min(vessel, plane)), so the cap comes out exactly flat. Where the path is so thin that smoothing would
   pinch it off (centerline less than `neck_radius_mm` from the wall), it is widened to that radius and
   reported as a "neck" (a thin join, a tight stenosis, or a too-thin bridge: a person should look).
   The zero level is extracted with marching cubes; the wall is lightly smoothed (Taubin), the caps not.
3. Named faces. FaceID 1 = wall, 2 = inlet (by default the widest open end), 3.. = outlets, each named by
   the anatomy-map artery its end lies in. Faces in vessel a repair added are marked Bridged.
4. Checks: closed (every edge shared by exactly two triangles), manifold, one piece, genus 0, exactly one
   flat cap per open end, cap width vs the centerline radius, volume vs the mask it was made from.

Plain geometry (numpy, scipy, scikit-image): no AI, tested on synthetic tubes. Coordinates of the output
are scanner mm (the mask's affine), the same frame as the CT and the centerline .vtp.
"""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from skimage.measure import euler_number, marching_cubes

from conductor.core.centerline_tree import OCCLUSION_END, CenterlineTree
from conductor.core.connectivity import label_pieces

WALL, INLET = 1, 2
INLET_END, OUTLET_END, CLOSED_END, LEFT_OUT = "inlet", "outlet", "closed", "left_out"


@dataclass
class End:
    """One end of the tree: where it is cut (or why not) and what the cap came out like."""
    node: int  # tree node id of the tip
    segment: int  # the tree segment it ends
    artery: str | None  # anatomy name of that segment
    kind: str  # INLET_END | OUTLET_END | CLOSED_END (possible occlusion) | LEFT_OUT (not in the main piece)
    zone: str = ""  # face-zone name ("inlet", "outlet_<artery>"), "" if not cut
    face_id: int = 0
    radius_mm: float = 0.0  # centerline radius at the cut
    moved_back_mm: float = 0.0  # how far the cut was moved back to reach min_outlet_d_mm
    short: bool = False  # the end's segment was too short for the usual cut depth
    caps: int = 0  # pieces of flat cap at this end (1 expected for a cut end)
    cap_d_mm: float = 0.0  # cap width (diameter of a disc of the same area)
    cap_flat_mm: float = 0.0  # largest distance of a cap vertex from the cut plane
    center: list[float] = field(default_factory=list)  # cut centre, scanner mm
    normal: list[float] = field(default_factory=list)  # out of the vessel, scanner frame
    # internal, voxel-mm frame of the crop (not written out)
    _o: np.ndarray | None = field(default=None, repr=False)
    _n: np.ndarray | None = field(default=None, repr=False)
    _R: float = field(default=0.0, repr=False)
    _L: float = field(default=0.0, repr=False)
    _own: tuple = field(default=(), repr=False)  # tree segments whose vessel this end's cut may remove

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}


@dataclass
class Surface:
    vertices: np.ndarray  # (N, 3) scanner mm
    faces: np.ndarray  # (M, 3) vertex indices, outward-facing (counter-clockwise seen from outside)
    face_id: np.ndarray  # (M,) WALL, INLET, 3.. outlets
    bridged: np.ndarray  # (M,) bool: the face lies in vessel a repair added
    ends: list[End]
    necks: list[list[float]]  # scanner-mm centerline points widened to neck_radius_mm
    checks: dict
    settings: dict

    def zones(self) -> dict[int, str]:
        z = {WALL: "wall"}
        z.update({e.face_id: e.zone for e in self.ends if e.face_id})
        return z

    def to_dict(self) -> dict:
        return {"checks": self.checks, "ends": [e.to_dict() for e in self.ends], "zones": self.zones(),
                "necks": self.necks, "settings": self.settings}


def build_surface(mask, spacing, tree: CenterlineTree, affine=None, added=None, grid_mm=None, **options) -> Surface:
    """Closed surface of `mask` with flat named ends at the open tips of `tree` (see the module doc).

    added: voxels a repair put in (faces there are marked Bridged).
    inlet: "largest" (the widest open end) or a tree node id.
    grid_mm: surface grid (default: half the finest voxel size; if that surface has a loop the mask itself
             does not have, a grid ambiguity, it is rebuilt once on a 1.5x finer grid).
    sigma_mm: smoothing (default 0.6 voxel).
    match_volume: shift the surface level so it holds the mask's volume (undoes the inward pull of smoothing).
    """
    surf = _build_surface(mask, spacing, tree, affine, added, grid_mm, **options)
    if grid_mm is None and surf.checks["loops"] > surf.checks["mask_loops"]:
        finer = _build_surface(mask, spacing, tree, affine, added, surf.settings["grid_mm"] / 1.5, **options)
        if finer.checks["loops"] < surf.checks["loops"]:
            finer.settings["finer_grid_because"] = f"{surf.checks['loops']} loop(s) on the default grid, not in the mask"
            return finer
    return surf


def mask_loops(mask) -> int:
    """Tunnels through a (one-piece) mask: 1 + enclosed holes - Euler number (6-connected)."""
    m = np.pad(np.asarray(mask) > 0, 1)
    holes = ndimage.label(~m)[1] - 1
    return max(int(1 + holes - euler_number(m, connectivity=1)), 0)


def _build_surface(mask, spacing, tree: CenterlineTree, affine=None, added=None, grid_mm=None, inlet="largest",
                   sigma_mm=None, cut_mm=3.0, min_outlet_d_mm=1.5, back_mm=15.0, neck_radius_mm=0.8,
                   margin_mm=1.0, smooth_iterations=10, match_volume=True) -> Surface:
    full = np.asarray(mask) > 0
    sp = np.asarray(spacing, float)
    grid = float(grid_mm or sp.min() / 2)
    sigma = float(sigma_mm if sigma_mm is not None else 0.6 * sp.mean())
    settings = {"grid_mm": round(grid, 3), "sigma_mm": round(sigma, 3), "cut_mm": cut_mm,
                "min_outlet_d_mm": min_outlet_d_mm, "back_mm": back_mm, "neck_radius_mm": neck_radius_mm,
                "margin_mm": margin_mm, "smooth_iterations": smooth_iterations, "inlet": inlet}
    if not full.any() or not tree.segments:
        raise ValueError("empty mask or no centerline tree: nothing to build a surface from")

    # Main piece only: the largest connected piece of the mask (the rest is reported as left out).
    pieces, n_pieces = label_pieces(full)
    sizes = np.bincount(pieces.ravel())[1:]
    main = int(np.argmax(sizes)) + 1
    left_out_ml = float(sizes.sum() - sizes[main - 1]) * float(np.prod(sp)) / 1000
    keep = pieces == main

    # Crop with room for smoothing, then pad so the field is negative on every side (a closed surface).
    pad = int(np.ceil((3 * sigma + 3 * grid) / sp.min())) + 2
    found = ndimage.find_objects(keep.astype(np.uint8))[0]
    lo = np.array([s.start for s in found]) - pad
    m = np.pad(keep[found], pad)
    sub_added = None if added is None else np.pad((np.asarray(added) > 0)[found], pad)

    def to_crop(vox):  # tree voxel index -> crop voxel-mm
        return (np.asarray(vox, float) - lo) * sp

    # Which tree segment each crop voxel is nearest to (cuts only remove an end's own vessel).
    seg_lab = np.zeros(m.shape, np.int32)
    for s in tree.segments:
        idx = np.asarray(s.points_vox, int) - lo
        ok = np.all((idx >= 0) & (idx < m.shape), axis=1)
        seg_lab[tuple(idx[ok].T)] = s.id + 1
    near = ndimage.distance_transform_edt(seg_lab == 0, sampling=sp, return_distances=False, return_indices=True)
    owner = seg_lab[tuple(near)] - 1  # -1 where there is no centerline at all

    ends = _plan_ends(tree, pieces, main, lo, sp, m, owner, inlet, cut_mm, min_outlet_d_mm, back_mm, margin_mm)

    # Signed distance of the mask (mm, + inside, 0 halfway between an inside and an outside voxel), smoothed.
    half = 0.5 * float(sp.mean())
    sdf = np.where(m, ndimage.distance_transform_edt(m, sampling=sp) - half,
                   -(ndimage.distance_transform_edt(~m, sampling=sp) - half)).astype(np.float32)
    sdf = ndimage.gaussian_filter(sdf, sigma / sp)
    shape_f = tuple(int(n) for n in np.floor((np.array(m.shape) - 1) * sp / grid) + 1)
    f = ndimage.affine_transform(sdf, np.full(3, grid) / sp, output_shape=shape_f, order=1, mode="nearest")
    # Smoothing pulls a curved wall slightly inward (about 0.1 mm on a 3 mm tube). Shift the level so the
    # smooth surface holds the same volume as the mask (at most half a voxel either way).
    offset = 0.0
    if match_volume:
        n_target = int(round(m.sum() * float(np.prod(sp)) / grid ** 3))
        if 0 < n_target < f.size:
            level = float(np.partition(f.ravel(), f.size - n_target)[f.size - n_target])
            offset = float(np.clip(-level, -half, half))
            f += offset
    settings["level_offset_mm"] = round(offset, 3)

    # Necks: centerline points the smoothed wall comes closer to than neck_radius_mm get a ball of that radius.
    neck_pts = []
    for s in tree.segments:
        if not keep[tuple(np.asarray(s.points_vox[len(s.points_vox) // 2]))]:
            continue  # a segment of a piece that is left out
        P = to_crop(s.points_vox)
        val = ndimage.map_coordinates(f, (P / grid).T, order=1, mode="nearest")
        for p in P[val < neck_radius_mm]:
            _paint_ball(f, p, neck_radius_mm, grid)
            neck_pts.append(p)

    # Cuts: min(vessel, plane) on the fine grid, and the same rule on the mask's voxels (for the volume check).
    trimmed = m.copy()
    f_wall = f.copy()  # the vessel without the cuts: where the wall really is, for the cap rims
    for e in ends:
        if e.kind in (INLET_END, OUTLET_END):
            _apply_cut(f, e, grid, owner, sp)
            _apply_cut_voxels(trimmed, e, owner, sp)

    # what is left beyond a cut but outside its cut radius falls off as a separate piece: compare like with like
    tl, tn = label_pieces(trimmed)
    if tn > 1:
        trimmed = tl == (int(np.argmax(np.bincount(tl.ravel())[1:])) + 1)
    f[f == 0] = 1e-6  # no vertex exactly on a grid point (it would make zero-area triangles)
    verts, faces, _, _ = marching_cubes(f, 0.0, spacing=(grid,) * 3, allow_degenerate=False)
    faces = faces.astype(np.int64)
    verts, faces, n_surface_pieces, dropped_ml = _largest_component(verts, faces)

    # Which vertices lie on a cut plane (they are kept flat), then light smoothing of the wall only.
    on_cap = np.full(len(verts), -1)
    for k, e in enumerate(ends):
        if e.face_id:
            d = (verts - e._o) @ e._n
            radial = np.linalg.norm((verts - e._o) - d[:, None] * e._n, axis=1)
            flat = (np.abs(d) < 1e-3 * grid) & (radial <= e._R + grid)
            # The rim: marching cubes rounds the corner where the cap meets the wall over about one grid
            # cell. Vertices of that ring (next to the cap, within 0.6 grid of the plane) are moved onto the
            # plane, so the flat cap covers the whole cross-section, not a disc one cell narrower.
            ring = np.zeros(len(verts), bool)
            ring[np.unique(faces[np.any(flat[faces], axis=1)])] = True
            ring &= ~flat & (np.abs(d) <= 0.6 * grid) & (radial <= e._R + grid)
            verts[ring] -= d[ring, None] * e._n
            on_cap[flat | ring] = k
    fid = np.full(len(faces), WALL, np.int32)
    for k, e in enumerate(ends):
        if e.face_id:
            fid[np.all(on_cap[faces] == k, axis=1)] = e.face_id
            _push_rim(verts, faces[fid == e.face_id], e, f_wall, grid)
    if smooth_iterations:
        verts = _taubin(verts, faces, on_cap < 0, smooth_iterations)

    bridged = np.zeros(len(faces), bool)
    if sub_added is not None and sub_added.any():
        near_added = ndimage.binary_dilation(sub_added)
        c = np.round(verts[faces].mean(axis=1) / sp).astype(int)
        c = np.clip(c, 0, np.array(m.shape) - 1)
        bridged = near_added[tuple(c.T)]

    # Crop voxel-mm -> scanner mm.
    A = np.eye(4) if affine is None else np.asarray(affine, float)
    if affine is None:
        A[:3, :3] = np.diag(sp)
    to_scanner = lambda x: (np.asarray(x) / sp + lo) @ A[:3, :3].T + A[:3, 3]  # noqa: E731
    out_v = to_scanner(verts)
    if _signed_volume(out_v, faces) < 0:
        faces = faces[:, [0, 2, 1]]
    for e in ends:
        if e._o is not None:
            e.center = [round(float(v), 2) for v in to_scanner(e._o[None])[0]]
            nrm = (e._n / sp) @ A[:3, :3].T
            e.normal = [round(float(v), 4) for v in nrm / np.linalg.norm(nrm)]

    surf = Surface(out_v, faces, fid, bridged, ends, [[round(float(v), 2) for v in p] for p in to_scanner(
        np.asarray(neck_pts).reshape(-1, 3))], {}, settings)
    _cap_checks(surf, verts)
    surf.checks = _checks(surf, trimmed, sp, n_pieces, left_out_ml, n_surface_pieces, dropped_ml, tree, neck_pts)
    surf.checks["mask_loops"] = mask_loops(m)
    return surf


# --- planning the cuts ------------------------------------------------------------------------------


def _plan_ends(tree, pieces, main, lo, sp, m, owner, inlet, cut_mm, min_d, back_mm, margin_mm) -> list[End]:
    ends = []
    for node in tree.nodes:
        # an end = a node with one segment going somewhere: every tip, a junction whose other branches were
        # pruned as spurs, and one whose only other "branch" is a little loop back to itself (a skeleton
        # artefact around a small hole near the end)
        segs = [s for s in tree.segments if node.id in (s.start, s.end) and s.start != s.end]
        if len(segs) != 1:
            continue
        s = segs[0]
        loops_here = [x.id for x in tree.segments if x.start == x.end == node.id]
        vox = np.asarray(node.vox)
        in_main = bool(np.all((vox >= 0) & (vox < pieces.shape))) and pieces[tuple(vox)] == main
        kind = LEFT_OUT if not in_main else (CLOSED_END if node.tag == OCCLUSION_END else OUTLET_END)
        e = End(node.id, s.id, s.name, kind, _own=(s.id, *loops_here))
        if kind == OUTLET_END:
            pts = np.asarray(s.points_vox, float)
            rad = np.asarray(s.radius_mm, float)
            if s.end == node.id:
                pts, rad = pts[::-1], rad[::-1]
            P = (pts - lo) * sp  # crop voxel-mm, from the tip inward
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            depth = cut_mm
            if arc[-1] < cut_mm + 2 * sp.mean():
                depth, e.short = arc[-1] / 2, True
            i = i0 = min(int(np.searchsorted(arc, depth)), len(P) - 1)
            while 2 * rad[min(i, len(rad) - 1)] < min_d and arc[min(i, len(arc) - 1)] < depth + back_mm and i < len(P) - 1:
                i += 1
            i = min(i, len(P) - 1)
            e.moved_back_mm = round(float(arc[i] - arc[i0]), 1)
            e.radius_mm = float(rad[i])
            w = max(2.0, 1.5 * float(sp.max()), e.radius_mm)
            win = P[np.abs(arc - arc[i]) <= w]
            n = _direction(win if len(win) >= 2 else P[: i + 2])
            if (P[0] - P[i]) @ n < 0:
                n = -n  # out of the vessel, toward the tip
            e._o, e._n = P[i], n
            e._R = _section_radius(m, owner, s.id, P[i], n, sp, e.radius_mm) + margin_mm
            e._L = float(arc[i]) + 2 * e._R + 3 * float(sp.max())  # the end's vessel beyond the cut lies within this
        ends.append(e)

    open_ends = [e for e in ends if e.kind == OUTLET_END]
    if open_ends:
        if inlet == "largest":
            first = max(open_ends, key=lambda e: e.radius_mm)
        else:
            first = next((e for e in open_ends if e.node == int(inlet)), None)
            if first is None:
                raise ValueError(f"inlet node {inlet} is not an open end of the main tree")
        first.kind = INLET_END
    used: dict[str, int] = {}
    next_id = INLET + 1
    for e in sorted(ends, key=lambda e: (e.kind != INLET_END, e.node)):
        if e.kind == INLET_END:
            e.zone, e.face_id = "inlet", INLET
        elif e.kind == OUTLET_END:
            base = "outlet_" + (e.artery or f"end{e.node}")
            used[base] = used.get(base, 0) + 1
            e.zone = base if used[base] == 1 else f"{base}_{used[base]}"
            e.face_id, next_id = next_id, next_id + 1
    return sorted(ends, key=lambda e: (e.face_id == 0, e.face_id, e.node))


def _direction(P) -> np.ndarray:
    """Main direction of a run of points (unit vector)."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return np.array([1.0, 0.0, 0.0])
    _, _, vt = np.linalg.svd(P - P.mean(axis=0), full_matrices=False)
    return vt[0] / np.linalg.norm(vt[0])


def _section_radius(m, owner, seg, o, n, sp, r) -> float:
    """Largest distance from the cut centre to the mask's own cross-section at the cut (mm), half a voxel added."""
    reach = 2 * r + 3 * float(sp.max())
    lo = np.maximum(np.floor((o - reach) / sp).astype(int), 0)
    hi = np.minimum(np.ceil((o + reach) / sp).astype(int) + 1, m.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    idx = np.argwhere(m[box] & (owner[box] == seg)) + lo
    if not len(idx):
        return r + 0.5 * float(sp.max())
    x = idx * sp - o
    d = x @ n
    radial = np.linalg.norm(x - d[:, None] * n, axis=1)
    sel = np.abs(d) <= 0.75 * float(sp.max())
    sel &= radial <= reach
    return float(max(radial[sel].max() if sel.any() else r, r)) + 0.5 * float(sp.max())


def _cut_box(shape, step, e):
    lo = np.maximum(np.floor((e._o - e._L) / step).astype(int), 0)
    hi = np.minimum(np.ceil((e._o + e._L) / step).astype(int) + 1, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi)), lo


def _cut_value(x, e) -> np.ndarray:
    """Distance-like value of the cut (mm): > 0 on the kept side, < 0 in the removed end (beyond the plane,
    within the cut radius)."""
    d = (x - e._o) @ e._n
    radial = np.linalg.norm((x - e._o) - d[..., None] * e._n, axis=-1)
    return np.maximum(-d, radial - e._R)


def _apply_cut(f, e, grid, owner, sp):
    box, lo = _cut_box(f.shape, np.full(3, grid), e)
    x = (np.indices(f[box].shape).transpose(1, 2, 3, 0) + lo) * grid
    o = np.clip(np.round(x / sp).astype(int), 0, np.array(owner.shape) - 1)
    mine = np.isin(owner[tuple(np.moveaxis(o, -1, 0))], e._own)
    f[box] = np.where(mine, np.minimum(f[box], _cut_value(x, e)), f[box])


def _apply_cut_voxels(m, e, owner, sp):
    box, lo = _cut_box(m.shape, sp, e)
    x = (np.indices(m[box].shape).transpose(1, 2, 3, 0) + lo) * sp
    gone = np.isin(owner[box], e._own) & (_cut_value(x, e) < 0)
    m[box] &= ~gone


def _push_rim(verts, cap_faces, e, f_wall, grid):
    """Move the cap's rim out to the wall, within the cut plane.

    On the grid, the cut's own distance is tiny next to the plane, so marching cubes puts the rim at the
    last grid point inside the vessel instead of at the wall (up to one cell too far in). Each rim vertex
    (on a cap edge used once) is moved outward from the cap centre, in the plane, to where the uncut
    vessel's field crosses zero."""
    if not len(cap_faces):
        return
    ed = np.sort(np.concatenate([cap_faces[:, [0, 1]], cap_faces[:, [1, 2]], cap_faces[:, [2, 0]]]), axis=1)
    uniq, counts = np.unique(ed, axis=0, return_counts=True)
    rim = np.unique(uniq[counts == 1])
    if not len(rim):
        return
    centre = verts[np.unique(cap_faces)].mean(axis=0)
    u = verts[rim] - centre
    u -= (u @ e._n)[:, None] * e._n
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    t = np.linspace(0, 2 * grid, 17)
    pts = verts[rim][:, None, :] + t[None, :, None] * u[:, None, :]  # (rim, t, 3)
    val = ndimage.map_coordinates(f_wall, (pts.reshape(-1, 3) / grid).T, order=1, mode="nearest").reshape(len(rim), -1)
    for j, row in enumerate(val):
        if row[0] <= 0:
            continue
        k = np.argmax(row <= 0)
        if row[k] > 0:
            continue  # the wall is further than two cells: leave it
        frac = row[k - 1] / (row[k - 1] - row[k])
        verts[rim[j]] += (t[k - 1] + frac * (t[k] - t[k - 1])) * u[j]


def _paint_ball(f, p, r, grid):
    lo = np.maximum(np.floor((p - r - grid) / grid).astype(int), 0)
    hi = np.minimum(np.ceil((p + r + grid) / grid).astype(int) + 1, f.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    x = (np.indices(f[box].shape).transpose(1, 2, 3, 0) + lo) * grid
    f[box] = np.maximum(f[box], r - np.linalg.norm(x - p, axis=-1))


# --- mesh helpers -------------------------------------------------------------------------------------


def _largest_component(verts, faces):
    n = len(verts)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    g = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    flab = lab[faces[:, 0]]
    counts = np.bincount(flab, minlength=k)
    best = int(np.argmax(counts))
    dropped = abs(sum(_signed_volume(verts, faces[flab == c]) for c in range(k) if c != best)) / 1000
    faces = faces[flab == best]
    used = np.unique(faces)
    remap = np.full(n, -1)
    remap[used] = np.arange(len(used))
    pieces = int(np.sum(counts > 0))
    return verts[used], remap[faces], pieces, float(dropped)


def _taubin(verts, faces, movable, iterations, lam=0.5, mu=-0.53):
    n = len(verts)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    a = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    a.data[:] = 1.0
    deg = np.asarray(a.sum(axis=1)).ravel()
    w = sparse.diags(1.0 / np.maximum(deg, 1)) @ a
    v = verts.copy()
    mv = movable[:, None]
    for _ in range(iterations):
        for factor in (lam, mu):
            v = v + factor * np.where(mv, w @ v - v, 0.0)
    return v


def _signed_volume(v, f) -> float:
    if not len(f):
        return 0.0
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def _edge_counts(faces):
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return counts


def _cap_checks(surf: Surface, verts_crop):
    v, f = verts_crop, surf.faces
    for e in surf.ends:
        if not e.face_id:
            continue
        cf = f[surf.face_id == e.face_id]
        if not len(cf):
            continue
        used = np.unique(cf)
        remap = np.full(len(v), -1)
        remap[used] = np.arange(len(used))
        g = cf.ravel()
        r = remap[cf]
        ed = np.concatenate([r[:, [0, 1]], r[:, [1, 2]]])
        e.caps = connected_components(sparse.coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])),
                                                        shape=(len(used), len(used))), directed=False)[0]
        area = 0.5 * np.linalg.norm(np.cross(v[cf[:, 1]] - v[cf[:, 0]], v[cf[:, 2]] - v[cf[:, 0]]), axis=1).sum()
        e.cap_d_mm = round(float(2 * np.sqrt(area / np.pi)), 2)
        e.cap_flat_mm = round(float(np.abs((v[g] - e._o) @ e._n).max()), 4)


def _checks(surf, trimmed, sp, n_pieces, left_out_ml, n_surface_pieces, dropped_ml, tree, neck_pts) -> dict:
    counts = _edge_counts(surf.faces)
    V, F = len(np.unique(surf.faces)), len(surf.faces)
    E = len(counts)
    vol = abs(_signed_volume(surf.vertices, surf.faces)) / 1000
    mask_ml = float(trimmed.sum()) * float(np.prod(sp)) / 1000
    step = float(np.mean([np.linalg.norm(np.diff(np.asarray(s.points_vox, float) * sp, axis=0), axis=1).mean()
                          for s in tree.segments if len(s.points_vox) > 1] or [sp.mean()]))
    cut = [e for e in surf.ends if e.face_id]
    problems = []
    open_edges, nonmanifold = int((counts == 1).sum()), int((counts > 2).sum())
    if open_edges:
        problems.append(f"not closed: {open_edges} open edges")
    if nonmanifold:
        problems.append(f"{nonmanifold} edges shared by more than two triangles")
    loops = max((2 - (V - E + F)) // 2, 0) if not nonmanifold else 0  # the Euler count is only meaningful on a manifold
    in_cycles = _cycle_arteries(tree)
    if loops:
        where = f" (the centerline tree has loops through {', '.join(in_cycles)})" if in_cycles else ""
        problems.append(f"{loops} loop(s) in the surface{where}: vessels touching or a tunnel through the mask, "
                        "a false shortcut for flow")  # checks["mask_loops"] says how many the mask itself has
    if not any(e.kind == INLET_END for e in surf.ends):
        problems.append("no open end to use as the inlet")
    elif len(cut) < 2:
        why = " (the other end is closed at a possible occlusion)" if any(e.kind == CLOSED_END for e in surf.ends) else ""
        problems.append(f"only one open end{why}: a flow model needs an inlet and at least one outlet")
    for e in cut:
        if e.caps != 1:
            problems.append(f"{e.zone}: {e.caps} flat caps (1 expected)")
        elif e.cap_d_mm < 0.5 * 2 * e.radius_mm or e.cap_d_mm > 2.0 * 2 * e.radius_mm + 2 * float(sp.max()):
            problems.append(f"{e.zone}: cap {e.cap_d_mm} mm wide for a {2 * e.radius_mm:.1f} mm vessel")
    ratio = vol / mask_ml if mask_ml else 0.0
    if not 0.8 <= ratio <= 1.25:
        problems.append(f"surface volume {ratio:.2f}x the mask it was made from")
    return {"status": "ok" if not problems else "CHECK: " + "; ".join(problems), "problems": problems,
            "closed": open_edges == 0, "open_edges": open_edges, "nonmanifold_edges": nonmanifold,
            "euler": int(V - E + F), "loops": int(loops), "loop_arteries": in_cycles, "triangles": F, "vertices": V,
            "surface_ml": round(vol, 3), "mask_ml": round(mask_ml, 3), "vol_vs_mask": round(ratio, 3),
            "mask_pieces": int(n_pieces), "left_out_ml": round(left_out_ml, 3),
            "surface_pieces_before": n_surface_pieces, "dropped_ml": round(dropped_ml, 3),
            "open_ends": len(cut), "closed_ends": sum(e.kind == CLOSED_END for e in surf.ends),
            "left_out_ends": sum(e.kind == LEFT_OUT for e in surf.ends),
            "neck_mm": round(len(neck_pts) * step, 1),
            "bridged_area_share": round(float(_face_areas(surf)[surf.bridged].sum() / max(_face_areas(surf).sum(), 1e-9)), 3)}


def _cycle_arteries(tree) -> list[str]:
    """Names of the tree segments that lie on a loop (a segment whose two ends stay joined without it)."""
    adj: dict[int, list[tuple[int, int]]] = {}
    for sg in tree.segments:
        adj.setdefault(sg.start, []).append((sg.end, sg.id))
        adj.setdefault(sg.end, []).append((sg.start, sg.id))
    names = set()
    for sg in tree.segments:
        if sg.start == sg.end:
            on_loop = True
        else:
            seen, todo = {sg.start}, [sg.start]
            while todo:
                for nxt, sid in adj.get(todo.pop(), []):
                    if sid != sg.id and nxt not in seen:
                        seen.add(nxt)
                        todo.append(nxt)
            on_loop = sg.end in seen
        if on_loop:
            names.add(sg.name or f"segment {sg.id}")
    return sorted(names)


def region_mask(mask, anatomy, names, grow_vox=1) -> np.ndarray:
    """The part of `mask` inside the named anatomy-map arteries (grown by `grow_vox`), largest piece only.

    For a surface of one region (e.g. one carotid) instead of the whole tree: its ends at the region's
    border are cut flat like any other end."""
    want = np.zeros(np.asarray(mask).shape, bool)
    for n in names:
        st = anatomy.structure(n)
        if st is None:
            raise ValueError(f"the anatomy map has no {n}")
        want |= st
    if grow_vox:
        want = ndimage.binary_dilation(want, np.ones((3, 3, 3), bool), iterations=grow_vox)
    part = (np.asarray(mask) > 0) & want
    lab, n = label_pieces(part)
    if not n:
        raise ValueError(f"the mask has no vessel in {', '.join(names)}")
    return lab == (int(np.argmax(np.bincount(lab.ravel())[1:])) + 1)


def _face_areas(surf):
    v, f = surf.vertices, surf.faces
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)


# --- writing ------------------------------------------------------------------------------------------


def write_stl(path, vertices, faces, name="vessel") -> None:
    """Binary STL (what ANSYS, OpenFOAM's snappyHexMesh and most meshers read)."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    tri = v[f]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"], rec["v"] = nrm, tri
    header = f"solid {name} (conductor; scanner mm)".encode()[:80].ljust(80, b" ")
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(f)))
        fh.write(rec.tobytes())


def read_stl(path) -> tuple[np.ndarray, np.ndarray]:
    """Binary STL -> (vertices, faces), with identical corners merged."""
    data = Path(path).read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    tri = rec["v"].reshape(-1, 3).astype(np.float64)
    verts, inv = np.unique(tri, axis=0, return_inverse=True)
    return verts, inv.reshape(-1, 3)


def write_surface(surf: Surface, prefix) -> list[Path]:
    """<prefix>.stl (all), <prefix>_<zone>.stl per named face (wall, inlet, outlet_*), <prefix>.vtp
    (cell data FaceID and Bridged) and <prefix>_mesh.json (checks, ends, zones, necks, settings)."""
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    out = [prefix.with_name(prefix.name + ".stl")]
    write_stl(out[0], surf.vertices, surf.faces, prefix.name)
    for fid, zone in surf.zones().items():
        p = prefix.with_name(f"{prefix.name}_{zone}.stl")
        write_stl(p, surf.vertices, surf.faces[surf.face_id == fid], zone)
        out.append(p)
    out.append(prefix.with_name(prefix.name + ".vtp"))
    _write_vtp(surf, out[-1])
    out.append(prefix.with_name(prefix.name + "_mesh.json"))
    out[-1].write_text(json.dumps(surf.to_dict(), indent=1, default=float))
    return out


def _write_vtp(surf: Surface, path) -> None:
    def arr(name, values, kind, comps=1):
        raw = np.asarray(values, {"Float32": "<f4", "Int32": "<i4"}[kind]).tobytes()
        data = base64.b64encode(struct.pack("<I", len(raw)) + raw).decode()
        return (f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{comps}" format="binary">'
                f"{data}</DataArray>")

    f = surf.faces
    xml = ['<?xml version="1.0"?>',
           '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian" header_type="UInt32">', "<PolyData>",
           f'<Piece NumberOfPoints="{len(surf.vertices)}" NumberOfVerts="0" NumberOfLines="0" NumberOfStrips="0" '
           f'NumberOfPolys="{len(f)}">',
           '<CellData Scalars="FaceID">', arr("FaceID", surf.face_id, "Int32"),
           arr("Bridged", surf.bridged.astype(int), "Int32"), "</CellData>",
           "<Points>", arr("Points", surf.vertices.ravel(), "Float32", 3), "</Points>",
           "<Polys>", arr("connectivity", f.ravel(), "Int32"), arr("offsets", 3 * np.arange(1, len(f) + 1), "Int32"),
           "</Polys>", "</Piece>", "</PolyData>", "</VTKFile>"]
    Path(path).write_text("\n".join(xml) + "\n")
