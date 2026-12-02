"""
step_pipeline.py

STEP-only data pipeline for assembly classification.
Replaces the CATIA-based preprocessing by computing all features purely from
STEP geometry via OpenCASCADE (pythonocc-core).

Data flow
---------
STEP file  →  load_step_solids()
           →  merge_bearing_solids()     optional    → bearing sub-solids → 1 compound each
           →  compute_part_properties()   per solid  → 30-dim node features
           →  compute_all_distances()                → pairwise distances
           →  classify_contact_type()    per edge    → 4-dim edge attributes
           →  build_brep_graph()         per solid   → B-Rep Data (103-dim nodes, 12-dim edges)
           →  build_assembly_graph()                 → (brep_subgraphs, param_graph, props_df, old_to_new)

Part node features  (30-dim, FlatHeteroGNN 'part' nodes):
    volume, area,
    gx, gy, gz,                                (center of gravity)
    ixx, ixy, ixz, iyx, iyy, iyz, izx, izy, izz,  (inertia tensor)
    a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z,  (principal axes)
    m1, m2, m3,                                 (principal moments)
    lx, ly, lz,                                 (axis-aligned bounding box, inspection only)
    e1, e2, e3,                                 (sorted extents along the principal axes)
    fixed                                        (1 if fixed base part; not a model feature)
    The model uses NODE_FEATURE_COLS (11) via features.part_features().

Part contact edge attributes  (('part','contact','part')):
    [is_contact, is_planar_coincident, is_coaxial, is_angular]

B-Rep face node features  (103-dim, FlatHeteroGNN 'face' nodes for N_GRID=10):
    area_norm, closed_u, closed_v, shape_index[N_GRID × N_GRID]
    (shape index signed by the face orientation: convex > 0, concave < 0)

B-Rep face-adjacency edge features  (12-dim, ('face','adj','face') for N_GRID=10):
    length_norm, is_closed, curvature_scaled[N_GRID]
"""

import math
import os
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

# ── OpenCASCADE imports ──────────────────────────────────────────────────────
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.GProp import GProp_GProps
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SOLID, TopAbs_REVERSED, TopAbs_IN
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound, topods
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec

from features import FEATURE_VERSION

# ── Re-use atomic helpers from occ_helpers (single source of truth) ──────────
from occ_helpers import (
    cog_and_volume   as _lm_cog_and_volume,
    inertia_tensor   as _lm_inertia_tensor,
    principal_axes   as _lm_principal_axes,
    _occ             as _lm_occ,
)

# ── Constants ────────────────────────────────────────────────────────────────
N_GRID: int = 10            # grid resolution for shape index  (must match training data)
CONTACT_THRESHOLD: float = 0.01   # mm – parts are touching if distance ≤ this
# Mask grid points that lie
# outside a trimmed face with the sentinel 100, as in the preliminary work (Taba et al.).
# Off by default, so the stored graphs and all reported runs are unaffected.
MASK_TRIMMED: bool = os.environ.get("MASK_TRIMMED", "0") == "1"

# Stored part features (feature version 2, see features.py). The model-side
# transform (log1p, optional drop of gx/gy/gz) lives in features.part_features().
NODE_FEATURE_COLS = [
    "volume", "area",
    "gx", "gy", "gz",        # CoG, normalised per assembly — assembly frame, NOT pose-invariant
    "m1", "m2", "m3",        # principal moments (pose-invariant)
    "e1", "e2", "e3",        # sorted extents along the principal axes (pose-invariant)
]   # 11 stored features; the former 'fixed' flag was constant 0 and is gone


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load solids
# ─────────────────────────────────────────────────────────────────────────────

def load_step_solids(step_file) -> list:
    """
    Read a STEP file and return a list of TopoDS_Solid objects (one per body).
    Raises RuntimeError if the file cannot be read.
    """
    reader = STEPControl_Reader()
    if reader.ReadFile(str(step_file)) != IFSelect_RetDone:
        raise RuntimeError(f"Cannot read STEP file: {step_file}")
    reader.TransferRoots()
    shape = reader.OneShape()

    solids = []
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    while exp.More():
        solids.append(topods.Solid(exp.Current()))
        exp.Next()
    return solids


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Per-part geometric properties
# ─────────────────────────────────────────────────────────────────────────────

def _bounding_box(shape):
    """Returns (size[3], lmax) where lmax is the largest side length."""
    bbox = Bnd_Box()
    brepbndlib.Add(shape, bbox)
    if bbox.IsVoid():
        return np.zeros(3), 1.0
    xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
    size = np.array([xmax - xmin, ymax - ymin, zmax - zmin], dtype=float)
    lmax = float(np.max(size)) if np.max(size) > 0 else 1.0
    return size, lmax


def _principal_extents(solid, axes) -> np.ndarray:
    """Sorted extents of the solid along its principal inertia axes.

    Replaces the axis-aligned bounding box, which changes when a part is rotated
    (identical parts placed differently in an assembly got different lx/ly/lz).
    The extents are measured on a tessellation whose deflection scales with the
    part (0.5 % of the AABB's largest side), so small parts are not under-resolved.
    """
    _, lmax = _bounding_box(solid)
    pts = _tessellate_vertices(solid, deflection=max(1e-3, 0.005 * lmax))
    if pts.shape[0] < 2:
        size, _ = _bounding_box(solid)
        return np.sort(size)
    proj = pts @ np.asarray(axes, dtype=float).T     # rows of `axes` are unit vectors
    return np.sort(np.ptp(proj, axis=0))


def compute_part_properties(solid) -> dict:
    """
    Extract the scalar properties (incl. principal extents e1-e3) from one solid.

    Returns a dict with keys matching NODE_FEATURE_COLS (except 'fixed' which
    defaults to 0.0 and is set by the caller) plus 'gx','gy','gz' for node
    position.
    """
    size, _ = _bounding_box(solid)

    # ── Volume + CoG (via occ_helpers.cog_and_volume) ────────
    cog_arr, volume = _lm_cog_and_volume(solid)
    gx, gy, gz = float(cog_arr[0]), float(cog_arr[1]), float(cog_arr[2])

    # ── Inertia tensor (via occ_helpers.inertia_tensor) ──────
    I = _lm_inertia_tensor(solid)
    ixx, ixy, ixz = I[0, 0], I[0, 1], I[0, 2]
    iyx, iyy, iyz = I[1, 0], I[1, 1], I[1, 2]
    izx, izy, izz = I[2, 0], I[2, 1], I[2, 2]

    # ── Principal moments + axes (via occ_helpers.principal_axes) ───
    axes, eigvals = _lm_principal_axes(I)
    m1, m2, m3    = eigvals
    ax1, ax2, ax3 = axes  # already unit vectors, sorted by ascending eigenvalue

    # ── Surface area ─────────────────────────────────────────
    surf_props = GProp_GProps()
    brepgprop.SurfaceProperties(solid, surf_props)
    area = surf_props.Mass()

    lx, ly, lz = size
    e1, e2, e3 = _principal_extents(solid, (ax1, ax2, ax3))

    return {
        "volume": volume, "area": area,
        "gx": gx, "gy": gy, "gz": gz,
        "ixx": ixx, "ixy": ixy, "ixz": ixz,
        "iyx": iyx, "iyy": iyy, "iyz": iyz,
        "izx": izx, "izy": izy, "izz": izz,
        "a1x": ax1[0], "a1y": ax1[1], "a1z": ax1[2],
        "a2x": ax2[0], "a2y": ax2[1], "a2z": ax2[2],
        "a3x": ax3[0], "a3y": ax3[1], "a3z": ax3[2],
        "m1": m1, "m2": m2, "m3": m3,
        "lx": lx, "ly": ly, "lz": lz,      # AABB, kept for inspection only
        "e1": e1, "e2": e2, "e3": e3,
        "fixed": 0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Pairwise distances
# ─────────────────────────────────────────────────────────────────────────────

def _bbox_diag(bbox: Bnd_Box) -> float:
    """Diagonal length of a bounding box (0 if void)."""
    if bbox.IsVoid():
        return 0.0
    xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
    return math.sqrt((xmax-xmin)**2 + (ymax-ymin)**2 + (zmax-zmin)**2)


def _tessellate_vertices(solid, deflection: float = 0.5) -> np.ndarray:
    """Return Nx3 array of triangulation vertices (world coords)."""
    BRepMesh_IncrementalMesh(solid, deflection).Perform()
    verts = []
    exp = TopExp_Explorer(solid, TopAbs_FACE)
    while exp.More():
        face = topods.Face(exp.Current())
        loc  = TopLoc_Location()
        tri  = BRep_Tool.Triangulation(face, loc)
        if tri:
            trsf = loc.Transformation() if not loc.IsIdentity() else None
            for k in range(1, tri.NbNodes() + 1):
                p = tri.Node(k)
                if trsf is not None:
                    p = p.Transformed(trsf)
                verts.append((p.X(), p.Y(), p.Z()))
        exp.Next()
    return np.asarray(verts, dtype=np.float64) if verts else np.zeros((0, 3))


def compute_all_distances(
    solids: list,
    threshold: float = CONTACT_THRESHOLD,
    large_diag_quantile: float = 0.85,
    mesh_deflection: float = 0.5,
    mesh_safety_mm: float = 2.0,
) -> pd.DataFrame:
    """
    Compute minimum distances for all n*(n-1)/2 part pairs.

    Label-free smart strategy (inspired by occ_helpers._smart):
      1. Bbox pre-filter — skips obviously distant pairs
      2. If at least one of the two solids is "large" (bbox diag in the top
         `large_diag_quantile` of the assembly): use mesh KD-tree distance,
         which is dramatically faster than BRepExtrema on big shells.
         Fall back to BRepExtrema only when the mesh distance is below
         `mesh_safety_mm` (i.e. close to contact, where exactness matters).
      3. Otherwise: direct BRepExtrema_DistShapeShape.

    Returns a DataFrame with columns [part1, part2, distance].
    """
    n = len(solids)
    bboxes, diags = [], []
    for s in solids:
        bbox = Bnd_Box()
        brepbndlib.Add(s, bbox)
        bboxes.append(bbox)
        diags.append(_bbox_diag(bbox))

    # Decide which solids count as "large" purely from geometry
    if n == 0:
        return pd.DataFrame(columns=["part1", "part2", "distance"])
    diag_thresh = float(np.quantile(diags, large_diag_quantile)) if n > 5 else float("inf")
    is_large    = [d >= diag_thresh and d > 0 for d in diags]

    # Pre-tessellate only the large solids (one-time cost)
    from scipy.spatial import cKDTree
    meshes, trees = {}, {}
    for i, large in enumerate(is_large):
        if large:
            verts = _tessellate_vertices(solids[i], deflection=mesh_deflection)
            if len(verts) >= 4:
                meshes[i] = verts
                trees[i]  = cKDTree(verts)

    def _mesh_distance(i, j):
        """Min KD-tree distance between i's mesh vertices and j's, or None."""
        ti, tj = trees.get(i), trees.get(j)
        mi, mj = meshes.get(i), meshes.get(j)
        d_ij = d_ji = None
        if ti is not None and mj is not None and len(mj):
            d_ij = float(ti.query(mj, k=1)[0].min())
        if tj is not None and mi is not None and len(mi):
            d_ji = float(tj.query(mi, k=1)[0].min())
        if d_ij is None and d_ji is None:
            return None
        return min(d for d in (d_ij, d_ji) if d is not None)

    def _occ_distance(i, j):
        try:
            d = _lm_occ(solids[i], solids[j])   # occ_helpers.BRepExtrema wrapper
            return float(d) if d is not None else float("inf")
        except Exception:
            return float("inf")

    records = []
    for i, j in combinations(range(n), 2):
        # 1) bbox lower bound
        bbox_lb = bboxes[i].Distance(bboxes[j])
        if bbox_lb > threshold + 1.0:
            records.append({"part1": i, "part2": j, "distance": float(bbox_lb)})
            continue

        # 2) mesh-based path if either is large
        if is_large[i] or is_large[j]:
            md = _mesh_distance(i, j)
            if md is not None and md > mesh_safety_mm:
                # far enough that mesh sampling error is negligible
                records.append({"part1": i, "part2": j, "distance": md})
                continue
            # close to contact → use exact BRepExtrema
            records.append({"part1": i, "part2": j,
                            "distance": _occ_distance(i, j)})
            continue

        # 3) default: BRepExtrema
        records.append({"part1": i, "part2": j,
                        "distance": _occ_distance(i, j)})

    if not records:
        return pd.DataFrame(columns=["part1", "part2", "distance"])
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Contact type classification  (edge attributes)
# ─────────────────────────────────────────────────────────────────────────────

def _get_faces(solid) -> list:
    faces = []
    exp = TopExp_Explorer(solid, TopAbs_FACE)
    while exp.More():
        faces.append(topods.Face(exp.Current()))
        exp.Next()
    return faces


def _touching_face_pairs(solid_a, solid_b, threshold: float) -> list:
    """
    Return all (face_a, face_b) pairs whose minimum distance is ≤ threshold.
    Uses per-face bounding-box pre-filter.
    """
    faces_a = _get_faces(solid_a)
    faces_b = _get_faces(solid_b)

    pairs = []
    for fa in faces_a:
        bbox_a = Bnd_Box()
        brepbndlib.Add(fa, bbox_a)
        if bbox_a.IsVoid():
            continue
        for fb in faces_b:
            bbox_b = Bnd_Box()
            brepbndlib.Add(fb, bbox_b)
            if bbox_b.IsVoid():
                continue
            if bbox_a.Distance(bbox_b) > threshold + 0.5:
                continue
            try:
                d = _lm_occ(fa, fb)   # occ_helpers BRepExtrema wrapper
                if d is not None and d <= threshold:
                    pairs.append((fa, fb))
            except Exception:
                # Degenerate or invalid face geometry – skip this pair
                pass
    return pairs


def classify_contact_type(solid_a, solid_b,
                           threshold: float = CONTACT_THRESHOLD) -> np.ndarray:
    """
    Returns a 1-dim binary edge attribute vector: [coincidence]

    coincidence (index 0)
        Plane-plane: normals parallel AND face-planes are flush
            (plane-to-plane distance < COPLANAR_TOL).
        Cylinder-cylinder: axes are parallel AND radial offset < COAXIAL_TOL.
        Cylinder-plane: cylinder axis perpendicular to plane normal.
"""
    COPLANAR_TOL = 1e-3   # mm – plane-plane distance below this → coincident
    COAXIAL_TOL  = 1e-2   # mm – radial axis offset below this → coaxial
    PARALLEL_DOT = 0.98   # |cos θ| threshold for "parallel"

    pairs = _touching_face_pairs(solid_a, solid_b, threshold)
    if not pairs:
        return np.zeros(2, dtype=np.float32)

    has_coincidence = False

    for fa, fb in pairs:
        srf_a = BRepAdaptor_Surface(fa)
        srf_b = BRepAdaptor_Surface(fb)
        ta = srf_a.GetType()
        tb = srf_b.GetType()

        if ta == GeomAbs_Plane and tb == GeomAbs_Plane:
            pln_a = srf_a.Plane()
            pln_b = srf_b.Plane()
            na = pln_a.Axis().Direction()
            nb = pln_b.Axis().Direction()
            if abs(na.Dot(nb)) > PARALLEL_DOT:
                loc_a = pln_a.Location()
                loc_b = pln_b.Location()
                dx = loc_b.X() - loc_a.X()
                dy = loc_b.Y() - loc_a.Y()
                dz = loc_b.Z() - loc_a.Z()
                plane_sep = abs(dx * na.X() + dy * na.Y() + dz * na.Z())
                if plane_sep < COPLANAR_TOL:
                    has_coincidence = True

        elif ta == GeomAbs_Cylinder and tb == GeomAbs_Cylinder:
            cyl_a = srf_a.Cylinder()
            cyl_b = srf_b.Cylinder()
            da = cyl_a.Axis().Direction()
            db = cyl_b.Axis().Direction()
            if abs(da.Dot(db)) > PARALLEL_DOT:
                loc_a = cyl_a.Location()
                loc_b = cyl_b.Location()
                dx = loc_b.X() - loc_a.X()
                dy = loc_b.Y() - loc_a.Y()
                dz = loc_b.Z() - loc_a.Z()
                proj = dx * da.X() + dy * da.Y() + dz * da.Z()
                radial = math.sqrt(max(0.0, dx**2 + dy**2 + dz**2 - proj**2))
                if radial < COAXIAL_TOL:
                    has_coincidence = True

        elif (ta == GeomAbs_Cylinder and tb == GeomAbs_Plane) or \
             (ta == GeomAbs_Plane and tb == GeomAbs_Cylinder):
            cyl = srf_a.Cylinder() if ta == GeomAbs_Cylinder else srf_b.Cylinder()
            pln = srf_b.Plane()    if ta == GeomAbs_Cylinder else srf_a.Plane()
            if abs(cyl.Axis().Direction().Dot(pln.Axis().Direction())) > PARALLEL_DOT:
                has_coincidence = True

    return np.array([float(has_coincidence)], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  B-Rep graph generation  (inner graph)
# ─────────────────────────────────────────────────────────────────────────────

def _shape_index(geom_surf, u: float, v: float) -> float:
    """
    Koenderink–van Doorn shape index at (u, v):
        s = (2/π) arctan((κ_min + κ_max) / (κ_min − κ_max))

    Signed with respect to the GEOMETRIC surface normal; _face_node_vector() flips
    it for reversed faces. Planar points give 0. Umbilic points (kmin == kmax != 0,
    e.g. a sphere) give the limit of the formula, +-1 — they used to return 0 and
    were indistinguishable from planes.

    Returns 100.0 when OpenCASCADE reports the curvature as undefined.
    """
    try:
        props = GeomLProp_SLProps(geom_surf, u, v, 2, 1e-7)
        if not props.IsCurvatureDefined():
            return 100.0
        kmin = props.MinCurvature()
        kmax = props.MaxCurvature()
        if abs(kmin) + abs(kmax) < 1e-12:
            return 0.0                                  # planar point
        denom = kmin - kmax
        if abs(denom) < 1e-12:
            return 1.0 if (kmin + kmax) < 0 else -1.0   # umbilic: limit of the atan
        return (2.0 / math.pi) * math.atan((kmin + kmax) / denom)
    except Exception:
        return 100.0


def _face_node_vector(face, lmax: float, n_grid: int = N_GRID) -> np.ndarray:
    """
    103-dim node feature vector for one B-Rep face  (n_grid=10):
        [area_norm, closed_u, closed_v, shape_index[n_grid²]]
    """
    srf = BRepAdaptor_Surface(face)

    # Normalised surface area
    props = GProp_GProps()
    brepgprop.SurfaceProperties(face, props)
    area_norm = props.Mass() / (lmax * lmax) if lmax > 0 else 0.0

    closed_u = 1.0 if srf.IsUClosed() else 0.0
    closed_v = 1.0 if srf.IsVClosed() else 0.0

    # Parametric bounds
    u0, u1 = srf.FirstUParameter(), srf.LastUParameter()
    v0, v1 = srf.FirstVParameter(), srf.LastVParameter()

    # Underlying Geom_Surface for GeomLProp_SLProps
    loc = TopLoc_Location()
    geom_surf = BRep_Tool.Surface(face, loc)

    classifier = BRepTopAdaptor_FClass2d(face, 1e-9) if MASK_TRIMMED else None

    shape_vals = []
    for i in range(n_grid):
        for j in range(n_grid):
            u = u0 + (i + 0.5) * (u1 - u0) / n_grid
            v = v0 + (j + 0.5) * (v1 - v0) / n_grid
            if classifier is not None and classifier.Perform(gp_Pnt2d(u, v)) != TopAbs_IN:
                shape_vals.append(100.0)        # outside the trimmed face
                continue
            shape_vals.append(_shape_index(geom_surf, u, v))

    # The curvature above refers to the normal of the underlying Geom_Surface, which
    # ignores on which side the material is. A bore (REVERSED cylinder face) and a
    # shaft then got the same value. Flip the sign so that it follows the material:
    # convex (shaft, screw shank) > 0, concave (bore, nut thread) < 0.
    if face.Orientation() == TopAbs_REVERSED:
        shape_vals = [v if v == 100.0 else -v for v in shape_vals]

    return np.array([area_norm, closed_u, closed_v] + shape_vals, dtype=np.float32)


def _curve_length(cadaptor, t0: float, t1: float, n_pts: int = 20) -> float:
    """Arc length via polygon approximation."""
    ts = np.linspace(t0, t1, n_pts)
    pts = []
    p = gp_Pnt()
    for t in ts:
        cadaptor.D0(t, p)
        pts.append([p.X(), p.Y(), p.Z()])
    pts = np.array(pts)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _curvature_at_t(cadaptor, t: float) -> float:
    """Curvature κ = |r′ × r″| / |r′|³ at parameter t."""
    try:
        P, D1, D2 = gp_Pnt(), gp_Vec(), gp_Vec()
        cadaptor.D2(t, P, D1, D2)
        num = D1.Crossed(D2).Magnitude()
        den = D1.Magnitude() ** 3
        return num / den if den > 1e-12 else 0.0
    except Exception:
        return 0.0


def _edge_edge_vector(edge, lmax: float, n_samples: int = N_GRID) -> np.ndarray:
    """
    12-dim edge feature vector for one B-Rep curve  (n_samples=10):
        [length_norm, is_closed, curvature_scaled[n_samples]]

    Curvature is multiplied by lmax to make it dimensionless
    (curvature has units 1/length; scaling by lmax normalises to unit bbox).
    """
    ca = BRepAdaptor_Curve(edge)
    t0, t1 = ca.FirstParameter(), ca.LastParameter()

    length_norm = _curve_length(ca, t0, t1) / lmax if lmax > 0 else 0.0
    is_closed = 1.0 if ca.IsClosed() else 0.0

    ts = np.linspace(t0, t1, n_samples)
    curv_vals = [_curvature_at_t(ca, t) * lmax for t in ts]

    return np.array([length_norm, is_closed] + curv_vals, dtype=np.float32)


def _build_face_adjacency(shape):
    """
    Returns (face_list, adjacency) where
        adjacency : dict  (i, j) → TopoDS_Edge   (i < j)
    Uses edge hash codes to identify shared edges between faces.
    """
    face_list = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face_list.append(topods.Face(exp.Current()))
        exp.Next()

    # face → set of edge hash codes
    face_edge_hashes: list[dict] = []
    face_edge_objects: list[dict] = []
    for face in face_list:
        hashes, objects = {}, {}
        eexp = TopExp_Explorer(face, TopAbs_EDGE)
        while eexp.More():
            e = topods.Edge(eexp.Current())
            h = hash(e)
            hashes[h] = True
            objects[h] = e
            eexp.Next()
        face_edge_hashes.append(hashes)
        face_edge_objects.append(objects)

    adjacency: dict = {}
    for i in range(len(face_list)):
        for j in range(i + 1, len(face_list)):
            shared = set(face_edge_hashes[i]) & set(face_edge_hashes[j])
            if shared:
                h = next(iter(shared))
                adjacency[(i, j)] = face_edge_objects[i][h]

    return face_list, adjacency


def build_brep_graph(solid, n_grid: int = N_GRID, unify: bool = True) -> Data:
    """
    Build a B-Rep graph from one TopoDS_Solid.

    Returns torch_geometric.data.Data with:
        x          : (n_faces, 3 + n_grid²)  = (n_faces, 103) for n_grid=10
        edge_index : (2, 2*n_arcs + n_faces)  bidirectional + self-loops
        edge_attr  : (2*n_arcs + n_faces, 2 + n_grid)  = (..., 12) for n_grid=10
        y          : dummy label tensor [0]

    The output dimensions match the FlatHeteroGNN 'face' nodes (103-dim) and
    ('face','adj','face') edges (12-dim) for n_grid=10.
    """
    edge_feat_dim = 2 + n_grid        # 12 for n_grid=10
    node_feat_dim = 3 + n_grid * n_grid  # 103 for n_grid=10

    # Unify same-domain faces to obtain maximal faces (unique representation)
    if unify:
        try:
            unifier = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
            unifier.Build()
            shape = unifier.Shape()
        except Exception:
            shape = solid
    else:
        shape = solid

    _, lmax = _bounding_box(shape)

    # Face list and face adjacency
    face_list, adjacency = _build_face_adjacency(shape)
    n_faces = len(face_list)

    if n_faces == 0:
        return Data(
            x=torch.zeros((1, node_feat_dim), dtype=torch.float),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0, edge_feat_dim), dtype=torch.float),
            y=torch.tensor([0], dtype=torch.long),
        )

    # ── Node features ────────────────────────────────────────
    node_vecs = []
    for face in face_list:
        try:
            node_vecs.append(_face_node_vector(face, lmax, n_grid))
        except Exception:
            node_vecs.append(np.zeros(node_feat_dim, dtype=np.float32))
    x = torch.tensor(np.array(node_vecs), dtype=torch.float)

    # ── Edge features  (bidirectional) ───────────────────────
    if adjacency:
        arcs = list(adjacency.items())
        src = [i for (i, _), _ in arcs] + [j for (_, j), _ in arcs]
        dst = [j for (_, j), _ in arcs] + [i for (i, _), _ in arcs]

        edge_vecs = []
        for (_, __), edge in arcs:
            try:
                ev = _edge_edge_vector(edge, lmax, n_grid)
            except Exception:
                ev = np.zeros(edge_feat_dim, dtype=np.float32)
            edge_vecs.append(ev)
        edge_vecs = edge_vecs + edge_vecs   # mirror for bidirectionality

        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(np.array(edge_vecs), dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, edge_feat_dim), dtype=torch.float)

    # ── Self-loops (zero-attributed, consistent with existing pipeline) ───
    sl_idx = torch.arange(n_faces, dtype=torch.long)
    self_loop_index = torch.stack([sl_idx, sl_idx], dim=0)
    self_loop_attr = torch.zeros((n_faces, edge_feat_dim), dtype=torch.float)

    edge_index = torch.cat([edge_index, self_loop_index], dim=1)
    edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([0], dtype=torch.long),
        feature_version=FEATURE_VERSION,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Full assembly pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_assembly_graph(
    step_file,
    threshold: float = CONTACT_THRESHOLD,
    fixed_parts: set | None = None,
    scale: bool = True,
    n_grid: int = N_GRID,
    bearing_groups: dict | None = None,
):
    """
    Full STEP → (brep_subgraphs, param_graph, props_df, old_to_new) pipeline.

    Parameters
    ----------
    step_file   : path-like
        Path to the multi-body STEP assembly file.
    threshold   : float
        Contact distance threshold in mm (default 0.01).
    fixed_parts : set[int] | None
        Indices of parts that are fixed (base), in ORIGINAL solid numbering.
        None = none fixed.
    scale       : bool
        Apply StandardScaler to the 30-dim node feature matrix.
    n_grid      : int
        Grid resolution for B-Rep feature extraction (default 10).
    bearing_groups : dict | None
        {original_part_id: bearing_number} from compute_bearing_groups().
        Sub-solids of the same bearing are fused into one compound right
        after loading, so every downstream value (30-dim properties, contact
        edges, B-Rep graph) is computed for the whole bearing.

    Returns
    -------
    brep_subgraphs : list[Data]
        One B-Rep graph per part (x: 103-dim, edge_attr: 12-dim).
    param_graph    : Data
        Assembly-level parameter graph (x: 30-dim, edge_attr: 4-dim).
    props_df       : pd.DataFrame
        Raw (un-scaled) part properties for inspection or downstream use.
    old_to_new     : dict[int, int]
        Mapping original solid index → node index (identity when no merge).
    """
    step_file = Path(step_file)
    if fixed_parts is None:
        fixed_parts = set()

    solids = load_step_solids(step_file)
    print(f"[step_pipeline] {step_file.name}: {len(solids)} solids found")

    # ── Step 0: fuse bearing sub-solids into one compound per bearing ─────────
    old_to_new = {i: i for i in range(len(solids))}
    if bearing_groups:
        solids, old_to_new = merge_bearing_solids(solids, bearing_groups)
        fixed_parts = {old_to_new[i] for i in fixed_parts if i in old_to_new}
    n = len(solids)

    # ── Step 1: geometric properties ─────────────────────────────────────────
    print("[step_pipeline] computing part properties …")
    all_props = []
    for i, solid in enumerate(solids):
        props = compute_part_properties(solid)
        props["fixed"] = 1.0 if i in fixed_parts else 0.0
        all_props.append(props)
    props_df = pd.DataFrame(all_props)

    # ── Step 2: pairwise distances ────────────────────────────────────────────
    print("[step_pipeline] computing pairwise distances …")
    dist_df = compute_all_distances(solids, threshold)

    # ── Step 3: contact edges and their geometric type ────────────────────────
    print("[step_pipeline] classifying contact types …")
    touching = dist_df[dist_df["distance"] <= threshold].reset_index(drop=True)

    edge_list, edge_attrs = [], []
    for _, row in touching.iterrows():
        i, j = int(row["part1"]), int(row["part2"])
        attr = classify_contact_type(solids[i], solids[j], threshold)
        # undirected: add both directions
        edge_list += [(i, j), (j, i)]
        edge_attrs += [attr, attr]

    # ── Step 4: parameter graph (outer graph node / edge tensors) ─────────────
    node_matrix = props_df[NODE_FEATURE_COLS].values.astype(np.float32)
    if scale:
        scaler = StandardScaler()
        node_matrix = scaler.fit_transform(node_matrix).astype(np.float32)

    node_positions = props_df[["gx", "gy", "gz"]].values.astype(np.float32)

    if edge_list:
        ei = torch.tensor(np.array(edge_list, dtype=np.int64).T, dtype=torch.long)
        ea = torch.tensor(np.array(edge_attrs), dtype=torch.float)
    else:
        ei = torch.zeros((2, 0), dtype=torch.long)
        ea = torch.zeros((0, 2), dtype=torch.float)

    param_graph = Data(
        x=torch.tensor(node_matrix, dtype=torch.float),
        pos=torch.tensor(node_positions, dtype=torch.float),
        edge_index=ei,
        edge_attr=ea,
    )

    # ── Step 5: B-Rep subgraphs (inner graphs) ────────────────────────────────
    print("[step_pipeline] building B-Rep graphs …")
    node_feat_dim = 3 + n_grid * n_grid
    edge_feat_dim = 2 + n_grid
    brep_subgraphs = []
    for i, solid in enumerate(solids):
        print(f"  part {i + 1}/{n} …", end="\r")
        try:
            g = build_brep_graph(solid, n_grid=n_grid)
        except Exception as exc:
            warnings.warn(f"B-Rep graph failed for part {i}: {exc}")
            g = Data(
                x=torch.zeros((1, node_feat_dim), dtype=torch.float),
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                edge_attr=torch.zeros((0, edge_feat_dim), dtype=torch.float),
                y=torch.tensor([0], dtype=torch.long),
            )
        brep_subgraphs.append(g)
    print()
    print("[step_pipeline] done.")

    return brep_subgraphs, param_graph, props_df, old_to_new


# ─────────────────────────────────────────────────────────────────────────────
# Bearing-merge utilities
# ─────────────────────────────────────────────────────────────────────────────

MERGE_BEARINGS = True   # set False to restore original one-solid-per-node behaviour

# Description values (digits/separators stripped) that mark a bearing sub-part
BEARING_SUBPART_RE = "innerring|innenring|outerring|outering|aussenring|außenring|roller|ball|kugel|waelzkoerper|walzkorper"


def compute_bearing_groups(labels_csv) -> dict:
    """
    Parse a labels CSV and return {part_id: bearing_number} for bearing
    sub-parts that should be collapsed into one GNN node.

    Rule: Label == 'bearing' AND Description contains at least one digit.
    The last integer in the description string is the bearing number
    ('innerRing3', 'innerRing 3', 'inner_ring_3'  →  3).
    Label == 'bearing' with empty/NaN description → standalone, not merged.

    Logs a warning for any group that does not have exactly one innerRing
    and one outerRing, and for bearing sub-parts that lack an index
    (→ run scripts/preprocessing/number_bearing_csvs.py first).
    """
    import re as _re

    # sep=None sniffs the delimiter (some label files use ';' instead of ',')
    df = pd.read_csv(labels_csv, skipinitialspace=True, sep=None, engine="python")
    df.columns = df.columns.str.strip().str.lower()

    part_col  = next((c for c in df.columns if c in ("part_name", "object")), None)
    label_col = next((c for c in df.columns if c == "label"), None)
    desc_col  = next((c for c in df.columns if c not in (part_col, label_col)), None)

    if part_col is None or label_col is None or desc_col is None:
        return {}

    groups      = {}   # part_id → bearing_number
    group_descs = {}   # bearing_number → [normalised desc, ...]
    unnumbered  = []   # bearing sub-parts without an index in the description

    for _, row in df.iterrows():
        idx_str = str(row[part_col]).replace("Part", "").replace("part", "").strip()
        if not idx_str.isdigit():
            continue
        part_id = int(idx_str)

        if str(row[label_col]).strip().lower() != "bearing":
            continue

        desc = str(row[desc_col]).strip()
        if not desc or desc.lower() in ("nan", "none", ""):
            continue  # standalone bearing → leave untouched

        nums = _re.findall(r'\d+', desc)
        if not nums:
            if _re.search(BEARING_SUBPART_RE, _re.sub(r'[\s_\-]+', '', desc).lower()):
                unnumbered.append(f"Part{part_id}:{desc}")
            continue  # no digit → cannot assign to a group

        bearing_num = int(nums[-1])  # last integer = bearing index
        groups[part_id] = bearing_num
        # strip digits + separators for component-type validation
        group_descs.setdefault(bearing_num, []).append(
            _re.sub(r'[\s_\-\d]+', '', desc).lower()
        )

    if unnumbered:
        warnings.warn(
            f"[bearing_merge] {labels_csv}: {len(unnumbered)} bearing sub-parts "
            f"without bearing index (e.g. {unnumbered[:3]}) – they stay unmerged. "
            f"Run scripts/preprocessing/number_bearing_csvs.py to assign indices."
        )

    # Validate component counts
    for bnum, descs in group_descs.items():
        inner = sum(1 for d in descs if "innerring" in d or "innenring" in d)
        outer = sum(1 for d in descs if "outerring" in d or "aussenring" in d
                    or "außenring" in d or "outering" in d)
        if inner != 1 or outer != 1:
            warnings.warn(
                f"[bearing_merge] bearing #{bnum}: expected 1 innerRing + 1 outerRing, "
                f"got {inner} inner, {outer} outer (types: {descs}). Merging anyway."
            )

    return groups


def merge_bearing_solids(solids: list, bearing_groups: dict) -> tuple:
    """
    Fuse bearing sub-solids into one TopoDS_Compound per bearing, right after
    loading the STEP file.  Every downstream computation (30-dim part
    properties, pairwise distances, contact classification, B-Rep graph)
    then operates on the whole bearing:

        volume / area      : exact sums over the sub-solids (GProp on compound)
        gx, gy, gz         : exact combined centre of mass
        ixx … izz          : exact inertia tensor about the global origin
        a*, m1–m3          : eigendecomposition of the combined tensor
        lx, ly, lz         : exact AABB of the union
        B-Rep graph        : faces of all sub-solids in ONE graph
                             (disjoint components, shared part node)

    Parameters
    ----------
    solids         : list of TopoDS_Solid in STEP order (part_id = index).
    bearing_groups : {part_id: bearing_number} from compute_bearing_groups().

    Returns
    -------
    new_solids : list of TopoDS_Shape – one compound per bearing, original
                 solids elsewhere; order of first appearance is preserved.
    old_to_new : {old_part_id: new_part_id}
    """
    from collections import defaultdict

    n_orig = len(solids)

    bid_to_pids: dict = defaultdict(list)
    for pid, bid in sorted(bearing_groups.items()):
        if pid < n_orig:
            bid_to_pids[bid].append(pid)
        else:
            warnings.warn(f"[bearing_merge] part_id {pid} ≥ n_solids {n_orig}, skipped.")

    merged_pids = {pid for pids in bid_to_pids.values() for pid in pids}

    builder = BRep_Builder()
    group_shape: dict = {}
    for bid, pids in bid_to_pids.items():
        comp = TopoDS_Compound()
        builder.MakeCompound(comp)
        for pid in pids:
            builder.Add(comp, solids[pid])
        group_shape[bid] = comp

    new_solids: list = []
    old_to_new: dict = {}
    group_rep: dict = {}   # bid → new_pid
    for old_pid in range(n_orig):
        if old_pid in merged_pids:
            bid = bearing_groups[old_pid]
            if bid not in group_rep:
                group_rep[bid] = len(new_solids)
                new_solids.append(group_shape[bid])
            old_to_new[old_pid] = group_rep[bid]
        else:
            old_to_new[old_pid] = len(new_solids)
            new_solids.append(solids[old_pid])

    print(f"[bearing_merge] {n_orig} solids in, {len(bid_to_pids)} bearings "
          f"({len(merged_pids)} sub-solids) → {len(new_solids)} parts out")

    return new_solids, old_to_new


def load_step_solids_merged(step_file, labels_csv=None, merge: bool = MERGE_BEARINGS):
    """
    Single deterministic entry point for the Snakemake pipeline: load STEP solids
    and (optionally) fuse bearing sub-parts into one compound each.

    Because the merge is a deterministic function of (STEP solid order, labels
    CSV), every rule that calls this gets the SAME merged part list in the SAME
    order — so properties, distances, contacts and B-Rep graphs all share one
    consistent merged part indexing.

    Returns
    -------
    solids     : list of TopoDS shapes (compounds where a bearing was merged)
    old_to_new : {raw_solid_index: merged_part_index}  (identity if no merge)
    """
    solids = load_step_solids(step_file)
    old_to_new = {i: i for i in range(len(solids))}
    if merge and labels_csv is not None:
        groups = compute_bearing_groups(labels_csv)
        if groups:
            solids, old_to_new = merge_bearing_solids(solids, groups)
    return solids, old_to_new
