"""Centerline tree of a vessel mask: ordered centerlines with a radius per point, and where each part came from.

    tree = extract_tree(mask, spacing, added=repaired & ~original, occlusions=[...], anatomy=..., affine=...)
    tree.to_dict(); write_vtp(tree, "tree.vtp")

Every point carries a tag:
    "measured"  the vessel is in the mask as segmented;
    "bridged"   the point lies in vessel a repair added (a gap that was filled).
Every end of the tree (a "tip" node) can carry a tag too:
    "possible_occlusion"  the vessel stops at a break that QC read as a possible occlusion: it is
                          left open on purpose, and nothing downstream should assume flow there.

Short side spurs that skeletonization makes on a fat or bumpy vessel are pruned: a terminal segment
shorter than `spur_factor` x the vessel radius where it joins the tree is not a branch.
No AI here: this is plain geometry, tested on synthetic tubes.
"""

from __future__ import annotations

import base64
import struct
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from conductor.core.cldice import centerline
from conductor.core.connectivity import label_pieces
from conductor.core.skeleton import analyze

_CUBE = np.ones((3, 3, 3), bool)
MEASURED, BRIDGED, OCCLUSION_END = "measured", "bridged", "possible_occlusion"


@dataclass
class Node:
    id: int
    kind: str  # "tip" | "junction"
    vox: tuple[int, int, int]
    tag: str | None = None  # OCCLUSION_END for a tip that stops at a possible occlusion


@dataclass
class Segment:
    id: int
    start: int  # node id
    end: int  # node id
    points_vox: list[tuple[int, int, int]]  # ordered from start to end
    radius_mm: list[float]
    tags: list[str]  # MEASURED | BRIDGED, one per point
    length_mm: float
    piece: int  # which connected piece of the mask it lies in
    name: str | None = None  # anatomy-map structure most of it lies in

    @property
    def bridged_mm(self) -> float:
        return self.length_mm * self.tags.count(BRIDGED) / max(len(self.tags), 1)


@dataclass
class CenterlineTree:
    spacing: tuple[float, float, float]
    affine: list[list[float]] | None
    nodes: list[Node] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    pieces: int = 0

    @property
    def length_mm(self) -> float:
        return float(sum(s.length_mm for s in self.segments))

    @property
    def bridged_mm(self) -> float:
        return float(sum(s.bridged_mm for s in self.segments))

    def points(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """All centerline points (voxel coordinates), their radii (mm) and tags."""
        pts = [p for s in self.segments for p in s.points_vox]
        rad = [r for s in self.segments for r in s.radius_mm]
        tags = [t for s in self.segments for t in s.tags]
        return np.asarray(pts, int).reshape(-1, 3), np.asarray(rad, float), tags

    def to_dict(self) -> dict:
        return {"spacing": list(self.spacing), "affine": self.affine, "pieces": self.pieces,
                "length_mm": round(self.length_mm, 1), "bridged_mm": round(self.bridged_mm, 1),
                "nodes": [vars(n) for n in self.nodes],
                "segments": [vars(s) for s in self.segments]}

    @classmethod
    def from_dict(cls, d: dict) -> CenterlineTree:
        nodes = [Node(n["id"], n["kind"], tuple(n["vox"]), n.get("tag")) for n in d["nodes"]]
        segs = [Segment(s["id"], s["start"], s["end"], [tuple(p) for p in s["points_vox"]], s["radius_mm"],
                        s["tags"], s["length_mm"], s["piece"], s.get("name")) for s in d["segments"]]
        return cls(tuple(d["spacing"]), d.get("affine"), nodes, segs, d.get("pieces", 0))


def extract_tree(mask, spacing, added=None, occlusions=(), anatomy=None, affine=None,
                 spur_factor=1.5, occlusion_mm=12.0) -> CenterlineTree:
    """Centerline tree of a binary mask.

    added: voxels a repair put in (points inside them are tagged "bridged").
    occlusions: voxel points of possible occlusions (their ends and middle): the nearest tree node within
                `occlusion_mm` of each is tagged, and stubs near them are never pruned.
    anatomy: an AnatomyMap of the same CT, to name each segment by the artery it lies in.
    affine: voxel -> scanner mm, recorded so the tree can be written in scanner coordinates.
    """
    full = np.asarray(mask) > 0
    sp = np.asarray(spacing, float)
    tree = CenterlineTree(tuple(float(s) for s in sp), None if affine is None else np.asarray(affine).tolist())
    found = ndimage.find_objects(full.astype(np.uint8))
    if not found:
        return tree
    box = tuple(slice(max(s.start - 3, 0), min(s.stop + 3, n)) for s, n in zip(found[0], full.shape))
    lo = np.array([b.start for b in box])
    m = full[box]
    radius = ndimage.distance_transform_edt(m, sampling=sp)
    pieces, tree.pieces = label_pieces(m)
    occl = np.asarray([o for o in occlusions if o is not None], float).reshape(-1, 3)
    skel = _prune_spurs(centerline(m), radius, sp, spur_factor, keep_near=occl - lo, keep_mm=occlusion_mm)
    graph = analyze(skel)
    sub_added = None if added is None else (np.asarray(added) > 0)[box]

    # The voxels around each branch point (not in any segment) form one junction node per cluster.
    junction_vox = ndimage.binary_dilation(_mark(skel.shape, graph.branch_points), structure=_CUBE) & skel
    junctions, n_junctions = ndimage.label(junction_vox, structure=_CUBE)
    nodes: dict[tuple, int] = {}

    def node_for(key, kind, vox):
        if key not in nodes:
            nodes[key] = len(tree.nodes)
            tree.nodes.append(Node(len(tree.nodes), kind, tuple(int(v) for v in np.asarray(vox) + lo)))
        return nodes[key]

    for j in range(1, n_junctions + 1):  # one node per junction cluster, at its middle
        pts = np.argwhere(junctions == j)
        node_for(("j", j), "junction", pts[np.argmin(np.linalg.norm(pts - pts.mean(axis=0), axis=1))])

    for seg in range(1, graph.n_segments + 1):
        pts = graph.segment_points(seg)
        order = _order_chain(pts, sp)
        pts = pts[order]
        ends = []
        for p in (pts[0], pts[-1]):
            j = _adjacent_junction(junctions, p)
            ends.append(node_for(("j", j), "junction", p) if j else node_for(("t", tuple(p)), "tip", p))
        poly = [tuple(int(v) for v in p + lo) for p in pts]
        steps = np.linalg.norm(np.diff(pts * sp, axis=0), axis=1) if len(pts) > 1 else np.zeros(0)
        tags = [BRIDGED if sub_added is not None and sub_added[tuple(p)] else MEASURED for p in pts]
        tree.segments.append(Segment(
            id=len(tree.segments), start=ends[0], end=ends[1], points_vox=poly,
            radius_mm=[round(float(radius[tuple(p)]), 2) for p in pts], tags=tags,
            length_mm=round(float(steps.sum()) + float(sp.mean()), 2), piece=int(pieces[tuple(pts[0])]),
            name=_name_of(anatomy, [tuple(p + lo) for p in pts])))

    # Each end of a possible occlusion (and its middle) tags the nearest node of the tree: usually a tip,
    # a junction when the occlusion sits right at a branch's origin.
    if len(occl) and tree.nodes:
        where = np.asarray([n.vox for n in tree.nodes], float)
        for o in occl:
            d = np.linalg.norm((where - o) * sp, axis=1)
            i = int(np.argmin(d))
            if d[i] <= occlusion_mm:
                tree.nodes[i].tag = OCCLUSION_END
    return tree


def _prune_spurs(skel, radius, sp, factor, rounds=3, keep_near=None, keep_mm=12.0):
    """Drop short terminal side branches: shorter than `factor` x the radius where they join the tree.

    A short stub that ends near a possible occlusion (`keep_near`, voxel coordinates) is kept: it is the
    vessel's real end at the blockage, not a skeletonization spur."""
    skel = skel.copy()
    for _ in range(rounds):
        graph = analyze(skel)
        if not len(graph.branch_points):
            break
        near_branch = ndimage.binary_dilation(_mark(skel.shape, graph.branch_points), structure=_CUBE,
                                              iterations=2)
        removed = False
        # an end that sits inside a junction's shell (no segment of its own) is a one- or two-voxel stub
        for p in graph.endpoints:
            if graph.segments[tuple(p)] == 0 and near_branch[tuple(p)]:
                if keep_near is not None and len(keep_near) and (
                        np.linalg.norm((keep_near - p) * sp, axis=1).min() <= keep_mm):
                    continue
                skel[tuple(p)] = False
                removed = True
        for seg in graph.terminal_segments():
            pts = graph.segment_points(seg)
            if not near_branch[tuple(pts.T)].any():
                continue  # a whole separate piece, or a vessel with no branches: keep it
            if keep_near is not None and len(keep_near):
                d = np.linalg.norm((pts[:, None, :] - keep_near[None, :, :]) * sp, axis=2)
                if d.min() <= keep_mm:
                    continue
            length = len(pts) * float(sp.mean())
            bp = graph.branch_points  # the vessel's radius where the spur leaves it
            j = bp[np.argmin(np.linalg.norm((bp[:, None, :] - pts[None, :, :]) * sp, axis=2).min(axis=1))]
            base = float(radius[tuple(j)])
            if length < factor * base:
                skel[tuple(pts.T)] = False
                removed = True
        if not removed:
            break
    return skel


def _order_chain(pts, sp):
    """Indices that put a chain of 26-connected voxels in order, from one end to the other."""
    if len(pts) <= 2:
        return np.arange(len(pts))
    index = {tuple(p): i for i, p in enumerate(pts)}
    offsets = [np.array(o) - 1 for o in np.ndindex(3, 3, 3) if o != (1, 1, 1)]
    nbrs = [[index[q] for o in offsets if (q := tuple(p + o)) in index] for p in pts]
    start = min(range(len(pts)), key=lambda i: len(nbrs[i]))  # an end has the fewest neighbours
    order, seen, cur = [start], {start}, start
    while True:
        nxt = [j for j in nbrs[cur] if j not in seen]
        if not nxt:
            break
        cur = min(nxt, key=lambda j: np.linalg.norm((pts[j] - pts[cur]) * sp))  # nearest first (6- before 26-)
        order.append(cur)
        seen.add(cur)
    rest = [i for i in range(len(pts)) if i not in seen]  # a little side bump left over: append by distance
    return np.array(order + sorted(rest, key=lambda i: np.linalg.norm((pts[i] - pts[order[-1]]) * sp)))


def _adjacent_junction(junctions, p) -> int:
    box = tuple(slice(max(int(v) - 1, 0), int(v) + 2) for v in p)
    ids = np.unique(junctions[box])
    ids = ids[ids > 0]
    return int(ids[0]) if len(ids) else 0


def _mark(shape, pts) -> np.ndarray:
    out = np.zeros(shape, bool)
    if len(pts):
        out[tuple(np.asarray(pts).T)] = True
    return out


def _name_of(anatomy, pts) -> str | None:
    if anatomy is None or not pts:
        return None
    counts: dict[str, int] = {}
    idx = tuple(np.asarray(pts).T)
    for task, labels in anatomy.maps.items():
        vals, n = np.unique(labels[idx], return_counts=True)
        for v, c in zip(vals, n):
            if v:
                name = anatomy.names[task].get(int(v), f"{task}_{v}")
                counts[name] = counts.get(name, 0) + int(c)
    if not counts:
        return None
    name, c = max(counts.items(), key=lambda kv: kv[1])
    return name if c >= 0.5 * len(pts) else None


# --- VTK PolyData (.vtp) for VMTK / SimVascular / ParaView --------------------------------------


def write_vtp(tree: CenterlineTree, path) -> None:
    """Write the tree as VTK XML PolyData: one line per segment, point data Radius (mm), Bridged (0/1),
    cell data SegmentId and Piece. Points are in scanner mm when the tree has an affine, else voxel x spacing."""
    pts_vox, rad, tags = tree.points()
    if tree.affine is not None:
        a = np.asarray(tree.affine, float)
        xyz = pts_vox @ a[:3, :3].T + a[:3, 3]
    else:
        xyz = pts_vox * np.asarray(tree.spacing, float)
    conn, offsets, k = [], [], 0
    for s in tree.segments:
        conn += list(range(k, k + len(s.points_vox)))
        k += len(s.points_vox)
        offsets.append(k)

    def arr(name, values, kind, comps=1):
        fmt = {"Float32": "f", "Int32": "i"}[kind]
        raw = struct.pack(f"<{len(values)}{fmt}", *values)
        data = base64.b64encode(struct.pack("<I", len(raw)) + raw).decode()
        return (f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{comps}" format="binary">'
                f"{data}</DataArray>")

    xml = ['<?xml version="1.0"?>',
           '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian" header_type="UInt32">',
           "<PolyData>",
           f'<Piece NumberOfPoints="{len(xyz)}" NumberOfVerts="0" NumberOfLines="{len(tree.segments)}" '
           'NumberOfStrips="0" NumberOfPolys="0">',
           "<PointData Scalars=\"Radius\">", arr("Radius", rad.astype(float).tolist(), "Float32"),
           arr("Bridged", [int(t == BRIDGED) for t in tags], "Int32"), "</PointData>",
           "<CellData>", arr("SegmentId", [s.id for s in tree.segments], "Int32"),
           arr("Piece", [s.piece for s in tree.segments], "Int32"), "</CellData>",
           "<Points>", arr("Points", xyz.astype(float).ravel().tolist(), "Float32", 3), "</Points>",
           "<Lines>", arr("connectivity", conn, "Int32"), arr("offsets", offsets, "Int32"), "</Lines>",
           "</Piece>", "</PolyData>", "</VTKFile>"]
    with open(path, "w") as f:
        f.write("\n".join(xml) + "\n")
