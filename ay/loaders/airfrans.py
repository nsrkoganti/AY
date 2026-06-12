"""
airfrans_dataset.py — AirFRANS real RANS CFD dataset loader.

Loads the AirFRANS dataset (Bonnet et al. 2022) — 1001 OpenFOAM RANS k-ω SST
simulations of 2D airfoils at varying Reynolds number, angle of attack, camber,
and thickness. This is real CFD data equivalent to StarCCM+/ANSYS Fluent output.

Each case: ~177k nodes with fields: U (velocity), p (pressure), nut (eddy viscosity)
Flow parameters encoded in the filename: Re_inf, AoA, camber, thickness.

Node features [N, 21] — compatible with UniversalPhysicsModel:
  0-2  : x, y, z  (spatial coordinates, chord-normalised)
  3    : domain_id  (0=fluid)
  4    : inlet_bc   (0/1)
  5    : outlet_bc  (0/1)
  6    : wall_bc    (0/1 — airfoil surface nodes)
  7    : sdf_norm   (wall distance / 5 chords, clipped to [0,1])
  8    : surface_flag (1 if on airfoil surface)
  9    : Re_norm    (Reynolds number / Re_ref)
  10   : AoA_norm   (angle of attack / 90 deg)
  11   : U_inf_norm (freestream speed / U_ref)
  12   : nut_ref    (0 — freestream turbulent viscosity, normalised)
  13   : curvature  (std-dev of neighbour edge lengths)
  14   : dist_to_le_norm  (distance to airfoil LE / 5 chords, clipped [0,1])
  15   : dist_to_te_norm  (distance to airfoil TE / 5 chords, clipped [0,1])
  16   : interior_flag (1 if not on any BC)
  17-19: rel_x, rel_y, rel_z  (relative position in bounding box [0,1])
  20   : boundary_layer_flag  (1 if implicit_distance > -0.05*chord)

Targets:
  'U': [N, 3]  velocity field (Ux, Uy, Uz)
  'p': [N, 1]  kinematic pressure field

Reference: Bonnet et al. (2022) "AirFRANS: High Fidelity Computational
Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier-Stokes Solutions"
NeurIPS 2022 Datasets and Benchmarks Track.
"""

from __future__ import annotations
import json
import re
import warnings
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Dataset download
# ---------------------------------------------------------------------------

def download_dataset(root: str = "data", force: bool = False) -> Path:
    """Download AirFRANS dataset from Zenodo directly to the cluster.

    Usage on Alvis:
        python -c "from ay.loaders.airfrans import download_dataset; download_dataset()"

    Parameters
    ----------
    root  : directory to save Dataset.zip and extract into
    force : re-download even if Dataset/ already exists
    """
    import urllib.request, zipfile, sys

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)

    dataset_dir = root_path / "Dataset"
    zip_path    = root_path / "Dataset.zip"

    if dataset_dir.exists() and not force:
        print(f"Dataset already exists at {dataset_dir} ({len(list(dataset_dir.iterdir()))} cases)")
        return dataset_dir

    url = "https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip"
    print(f"Downloading AirFRANS dataset from Extrality UPMC...")
    print(f"  URL:  {url}")
    print(f"  Dest: {zip_path}")
    print(f"  Size: ~9.3 GB — this will take a few minutes on the cluster")

    def _progress(count, block_size, total_size):
        pct = min(count * block_size * 100 / total_size, 100)
        mb  = count * block_size / 1e6
        sys.stdout.write(f"\r  {pct:.1f}%  ({mb:.0f} MB)")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, zip_path, reporthook=_progress)
    print(f"\nDownload complete. Extracting...")

    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(root_path)

    print(f"Extracted to {dataset_dir}")
    print(f"Cases: {len(list(dataset_dir.iterdir()))}")
    return dataset_dir


# ---------------------------------------------------------------------------
# Filename parser
# ---------------------------------------------------------------------------

def parse_case_name(name: str) -> Dict[str, float]:
    """Extract flow conditions from AirFRANS case folder name.

    Format: airFoil2D_SST_{U_inf}_{AoA}_{camber}_{thickness}[_{trail_angle}]
    """
    stem = name.replace("airFoil2D_SST_", "")
    parts = stem.split("_")
    out = {
        'U_inf':     float(parts[0]),
        'AoA_deg':   float(parts[1]),
        'camber':    float(parts[2]),
        'thickness': float(parts[3]),
    }
    if len(parts) > 4:
        out['trail_angle'] = float(parts[4])
    # Estimate Re from U_inf (chord=1m, ν_air ≈ 1.56e-5 m²/s at 25°C)
    out['Re'] = out['U_inf'] / 1.56e-5
    return out


# ---------------------------------------------------------------------------
# Mesh subsampling
# ---------------------------------------------------------------------------

def _subsample_mesh(
    coords:    np.ndarray,      # [N, 3]
    fields:    Dict[str, np.ndarray],
    n_target:  int,
    strategy:  str = 'random',  # 'random' | 'uniform' | 'surface_weighted'
    rng:       Optional[np.random.Generator] = None,
    force_keep: Optional[np.ndarray] = None,  # [N] bool — always retain these nodes
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """Subsample N_target nodes from a large mesh.

    Returns (coords_sub, fields_sub, kept_idx).

    ``force_keep`` nodes (e.g. the full airfoil surface, needed for an accurate
    pressure-integral C_L/C_D) are always retained; the strategy fills the
    remaining budget from the rest. The output may slightly exceed n_target
    when there are more forced nodes than the strategy would otherwise pick.
    """
    N = coords.shape[0]
    if N <= n_target:
        return coords, fields, np.arange(N)

    if rng is None:
        rng = np.random.default_rng(0)

    if force_keep is not None:
        keep_idx = np.where(force_keep)[0]
        K = len(keep_idx)
    else:
        keep_idx = np.array([], dtype=np.int64)
        K = 0

    if K >= n_target:
        # Budget entirely consumed by forced nodes: the sample contains ONLY
        # the airfoil surface and zero interior nodes — useless for training
        # volume fields. Loud warning instead of a silent degenerate sample.
        warnings.warn(
            f"_subsample_mesh: force_keep has {K} nodes but n_target={n_target}; "
            "returning forced (surface) nodes only — no interior/volume nodes "
            "sampled. Increase n_target.", RuntimeWarning)
        idx = keep_idx
    else:
        n_extra = n_target - K
        pool_mask = np.ones(N, dtype=bool)
        pool_mask[keep_idx] = False
        pool_idx = np.where(pool_mask)[0]

        if strategy == 'surface_weighted':
            impl_dist = fields.get('implicit_distance', np.zeros(N))
            near_surface = np.abs(impl_dist) < 0.1
            
            surf_pool = np.where(pool_mask & near_surface)[0]
            far_pool  = np.where(pool_mask & (~near_surface))[0]

            n_surf_wanted = max(0, (n_target // 2) - K)
            n_far_wanted  = n_extra - n_surf_wanted

            if len(surf_pool) < n_surf_wanted:
                n_surf_extra = len(surf_pool)
                n_far_extra = n_extra - n_surf_extra
            elif len(far_pool) < n_far_wanted:
                n_far_extra = len(far_pool)
                n_surf_extra = n_extra - n_far_extra
            else:
                n_surf_extra = n_surf_wanted
                n_far_extra = n_far_wanted

            surf_idx = rng.choice(surf_pool, size=n_surf_extra, replace=False)
            far_idx  = rng.choice(far_pool, size=n_far_extra, replace=False)
            extra_idx = np.concatenate([surf_idx, far_idx])
        else:
            extra_idx = rng.choice(pool_idx, size=n_extra, replace=False)

        idx = np.concatenate([keep_idx, extra_idx])

    idx = np.sort(idx)
    return coords[idx], {k: v[idx] for k, v in fields.items()}, idx


# ---------------------------------------------------------------------------
# Graph construction from point cloud
# ---------------------------------------------------------------------------

def _knn_edges(coords: np.ndarray, k: int = 8) -> np.ndarray:
    """Build undirected (bidirectional) k-NN edges from a point cloud.

    Returns a deduplicated [E, 2] edge array. Vectorised — no Python per-node
    loop — so it scales to the ~10⁵-node full meshes used by official scoring.
    """
    from scipy.spatial import cKDTree
    n = len(coords)
    if n <= 1:
        return np.empty((0, 2), dtype=np.int64)

    tree = cKDTree(coords[:, :2])           # 2D airfoil — use x, y only
    kq = min(k + 1, n)                       # +1 because the nearest point is self
    _, inds = tree.query(coords[:, :2], k=kq)   # [n, kq] for kq > 1
    if kq <= 1:
        return np.empty((0, 2), dtype=np.int64)

    nbr = inds[:, 1:]                        # [n, kq-1] drop the self column
    src = np.repeat(np.arange(n), nbr.shape[1])
    dst = nbr.ravel()
    valid = dst < n                          # cKDTree pads missing neighbours with index == n
    src, dst = src[valid], dst[valid]

    # Bidirectional edge list
    all_src = np.concatenate([src, dst]).astype(np.int64)
    all_dst = np.concatenate([dst, src]).astype(np.int64)

    # Deduplicate via a single int64 key (src*n + dst): fast 1-D unique instead
    # of the slow structured np.unique(axis=0). Decoding preserves the same
    # lexicographic (src, dst) ordering.
    key = all_src * n + all_dst
    key = np.unique(key)
    return np.stack([key // n, key % n], axis=1)


def _edge_attr(coords: np.ndarray, ei: np.ndarray) -> np.ndarray:
    if len(ei) == 0:
        return np.zeros((0, 7), dtype=np.float32)
    src, dst = ei[:, 0], ei[:, 1]
    dc = coords[dst] - coords[src]         # [E, 3]
    el = np.linalg.norm(dc, axis=-1, keepdims=True)
    el_max = el.max() + 1e-8
    ea = np.concatenate([dc, el, el/el_max, np.zeros((len(ei), 2))], axis=-1)
    return ea.astype(np.float32)


def _coarse_graph(
    coords: np.ndarray,
    n_target: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build coarse graph for GNO pooling."""
    N  = len(coords)
    Nc = min(n_target, N)
    # Pick coarse nodes via uniform stride
    stride = max(N // Nc, 1)
    cidx   = np.arange(0, N, stride)[:Nc]
    Nc     = len(cidx)

    # One KD-tree over the coarse nodes, reused for both the fine→coarse
    # assignment and the coarse k-NN edge build (previously two identical trees).
    from scipy.spatial import cKDTree
    coarse_xy = coords[cidx, :2]
    tree = cKDTree(coarse_xy)
    _, n2c = tree.query(coords[:, :2])         # nearest coarse node per fine node

    # Build coarse edges (k-NN on coarse nodes)
    k_c = min(6, Nc - 1)
    if k_c >= 1:
        _, cinds = tree.query(coarse_xy, k=k_c+1)
        cinds = np.atleast_2d(cinds)
        ce_src, ce_dst = [], []
        for i in range(Nc):
            for j in cinds[i, 1:]:
                ce_src.append(i); ce_dst.append(j)
                ce_src.append(j); ce_dst.append(i)
        cei = np.unique(np.array([ce_src, ce_dst], dtype=np.int64).T, axis=0)
    else:
        cei = np.empty((0, 2), dtype=np.int64)

    if len(cei) == 0:
        cei = np.array([[i, (i+1)%Nc] for i in range(Nc)] +
                       [[(i+1)%Nc, i] for i in range(Nc)], dtype=np.int64)

    cc = coords[cidx]
    cd = cc[cei[:, 1]] - cc[cei[:, 0]]
    cl = np.linalg.norm(cd, axis=-1, keepdims=True)
    cea = np.concatenate([cd, cl, cl/(cl.max()+1e-8), np.zeros((len(cei), 2))], axis=-1)
    return cei.astype(np.int64), cea.astype(np.float32), n2c.astype(np.int64)


# ---------------------------------------------------------------------------
# Node feature builder [N, 21]
# ---------------------------------------------------------------------------

def _build_node_features(
    coords:       np.ndarray,        # [N, 3]
    impl_dist:    np.ndarray,        # [N]   negative wall distance
    flow:         Dict[str, float],
    surface_mask: np.ndarray,        # [N] bool — on airfoil surface
    U_ref:        float = 30.0,      # reference velocity [m/s]
    Re_ref:       float = 2e6,
) -> np.ndarray:
    """Build 21-dimensional node feature vector."""
    N = coords.shape[0]
    bbox_min = coords.min(0)
    bbox_max = coords.max(0)
    bbox_diag = np.linalg.norm(bbox_max - bbox_min) + 1e-8
    rel_pos   = (coords - bbox_min) / (bbox_max - bbox_min + 1e-8)

    # Near-field length scale for distance features. Normalising by the domain
    # bbox (hundreds of chords of farfield) compressed the boundary layer —
    # where pressure is won and lost — into ~1e-4 of the feature range.
    # 5 chords resolves the near field; beyond that the feature saturates at 1
    # (rel_pos still encodes farfield position).
    near_field = 5.0  # [m] = 5 chords (AirFRANS chord = 1 m)

    # Wall distance: implicit_distance is negative (0 at surface, -d away)
    wall_dist = -impl_dist   # positive wall distance [m]
    wall_dist_norm = np.clip(wall_dist / near_field, 0, 1)

    # Boundary layer flag: within 0.05 chord of surface
    bl_flag = (wall_dist < 0.05).astype(np.float32)

    # Leading and trailing edge positions — x-extremes of the AIRFOIL SURFACE.
    # (Previously taken from the whole volume mesh, which made these the
    # farfield-domain corners, not the LE/TE: the feature carried no airfoil
    # information at all.)
    if surface_mask.any():
        surf_xyz = coords[surface_mask]
        le_pos = surf_xyz[np.argmin(surf_xyz[:, 0])]
        te_pos = surf_xyz[np.argmax(surf_xyz[:, 0])]
    else:  # degenerate input (no surface nodes): fall back to domain extremes
        le_pos = np.array([coords[:, 0].min(), 0, 0])
        te_pos = np.array([coords[:, 0].max(), 0, 0])
    dist_le = np.clip(np.linalg.norm(coords - le_pos, axis=-1) / near_field, 0, 1)
    dist_te = np.clip(np.linalg.norm(coords - te_pos, axis=-1) / near_field, 0, 1)

    # Curvature proxy — std of distances to the 5 nearest neighbours, per node.
    # Vectorised (no Python per-node loop) so it scales to the ~177k-node full mesh
    # (evaluating at high n_nodes, near the full case size).
    from scipy.spatial import cKDTree
    tree = cKDTree(coords[:, :2])
    kq = min(6, N)
    _, knn = tree.query(coords[:, :2], k=kq)
    if kq > 1:
        nbr = np.clip(knn[:, 1:], 0, N - 1)                     # guard kd-tree padding on tiny meshes
        d_nbr = np.linalg.norm(coords[nbr] - coords[:, None, :], axis=-1)  # [N, kq-1]
        curvature = (d_nbr.std(axis=1) / bbox_diag).astype(np.float32)
    else:
        curvature = np.zeros(N, dtype=np.float32)

    surface = surface_mask.astype(np.float32)
    interior = (1.0 - surface)
    # Simple BC flags: wall=surface, inlet/outlet≈freestream far-field
    inlet  = (coords[:, 0] < bbox_min[0] + 0.1 * (bbox_max[0]-bbox_min[0])).astype(np.float32)
    outlet = (coords[:, 0] > bbox_max[0] - 0.1 * (bbox_max[0]-bbox_min[0])).astype(np.float32)

    Re_norm   = float(flow['Re'])   / Re_ref
    AoA_norm  = float(flow['AoA_deg']) / 90.0
    Uinf_norm = float(flow['U_inf']) / U_ref

    nf = np.stack([
        coords[:, 0],          # 0 x
        coords[:, 1],          # 1 y
        coords[:, 2],          # 2 z
        np.zeros(N),           # 3 domain_id
        inlet,                 # 4 inlet_bc
        outlet,                # 5 outlet_bc
        surface,               # 6 wall_bc (airfoil)
        wall_dist_norm,        # 7 sdf_norm
        surface,               # 8 surface_flag
        np.full(N, Re_norm, dtype=np.float32),    # 9  Re_norm
        np.full(N, AoA_norm, dtype=np.float32),   # 10 AoA_norm
        np.full(N, Uinf_norm, dtype=np.float32),  # 11 U_inf_norm
        np.zeros(N),           # 12 nut_ref
        curvature,             # 13 curvature
        dist_le.astype(np.float32),  # 14 dist_to_LE
        dist_te.astype(np.float32),  # 15 dist_to_TE
        interior,              # 16 interior_flag
        rel_pos[:, 0].astype(np.float32),  # 17 rel_x
        rel_pos[:, 1].astype(np.float32),  # 18 rel_y
        rel_pos[:, 2].astype(np.float32),  # 19 rel_z
        bl_flag,               # 20 boundary_layer_flag
    ], axis=-1).astype(np.float32)

    return nf  # [N, 21]


# ---------------------------------------------------------------------------
# Single-case loader
# ---------------------------------------------------------------------------

def _surface_geometry(
    coords:       np.ndarray,   # [N, 3] full volume-mesh node positions
    impl_dist:    np.ndarray,   # [N]    signed distance to airfoil (AirFRANS field)
    surface_mask: np.ndarray,   # [N] bool — airfoil surface nodes
    k_grad:       int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Outward unit normals and arc-length weights per node (zeros off-airfoil).

    AirFRANS airfoils are 2-D line contours, so VTK surface-normal algorithms
    (which need face cells) do not apply. Instead this derives:

      * normals — from the gradient of the signed-distance field
        ``implicit_distance`` (|∇d| = 1, points along the wall normal),
        estimated per surface node by a local least-squares fit over its
        k nearest volume neighbours in the x-y plane. Oriented outward
        (away from the airfoil interior).
      * weights — arc-length per surface node ≈ ½·(sum of distances to its two
        nearest surface neighbours), so Σ p·n·w approximates ∮ p·n dl.

    Sign convention: a globally flipped normal flips C_L and C_D identically for
    prediction and ground truth, so relative error and Spearman ρ are invariant
    to it; only the absolute coefficient sign depends on the convention.
    """
    from scipy.spatial import cKDTree

    N = coords.shape[0]
    normals = np.zeros((N, 3), dtype=np.float32)
    weights = np.zeros(N, dtype=np.float32)

    surf_idx = np.where(surface_mask)[0]
    if surf_idx.size < 3:
        return normals, weights

    xy = coords[:, :2].astype(np.float64)
    d  = impl_dist.astype(np.float64)

    # --- Normals via local SDF-gradient least squares (2-D, batched) ---
    # ∇d for each surface node solves A·g = b (A = neighbour offsets, b = SDF
    # diffs). Vectorised as a batched 2×2 normal-equations solve over ALL surface
    # nodes at once — replaces the per-node np.linalg.lstsq Python loop, which was
    # the dominant cold-cache cost (Ns LAPACK calls per case × 800 cases).
    vol_tree = cKDTree(xy)
    kq = min(k_grad + 1, N)
    _, nbr = vol_tree.query(xy[surf_idx], k=kq)          # [Ns, kq]
    nbr_off = nbr[:, 1:]                                  # [Ns, k] drop self
    A = xy[nbr_off] - xy[surf_idx][:, None, :]           # [Ns, k, 2]
    b = d[nbr_off] - d[surf_idx][:, None]                # [Ns, k]
    AtA = np.einsum('nki,nkj->nij', A, A)                # [Ns, 2, 2]
    Atb = np.einsum('nki,nk->ni', A, b)                  # [Ns, 2]
    AtA += np.eye(2, dtype=AtA.dtype)[None] * 1e-12      # regularize rank-deficient
    g = np.linalg.solve(AtA, Atb[:, :, None])[:, :, 0]   # [Ns, 2]  ∇d per surface node
    gn = np.linalg.norm(g, axis=1)                       # [Ns]
    valid = gn > 1e-12
    # implicit_distance is negative in the fluid and 0 at the wall, so ∇d points
    # INTO the airfoil (toward increasing d). The OUTWARD wall normal is −∇d.
    g_unit = -g[valid] / gn[valid][:, None]
    si_valid = surf_idx[valid]
    normals[si_valid, 0] = g_unit[:, 0].astype(np.float32)
    normals[si_valid, 1] = g_unit[:, 1].astype(np.float32)

    # --- Arc-length weights from the surface contour ---
    surf_xy = xy[surf_idx]
    s_tree = cKDTree(surf_xy)
    ks = min(3, surf_idx.size)
    dist, _ = s_tree.query(surf_xy, k=ks)                 # [Ns, ks] (col 0 = self = 0)
    if ks >= 3:
        arc = 0.5 * (dist[:, 1] + dist[:, 2])
    else:
        arc = dist[:, 1]
    weights[surf_idx] = arc.astype(np.float32)

    return normals, weights


def load_case(
    case_dir:     Path,
    n_nodes:      int  = 4000,
    k_neighbors:  int  = 8,
    n_coarse:     int  = 256,
    strategy:     str  = 'surface_weighted',
    rng:          Optional[np.random.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Load one AirFRANS case and return a graph dict.

    Parameters
    ----------
    case_dir    : path to one case folder
    n_nodes     : number of nodes to subsample
    k_neighbors : k-NN connectivity for graph edges
    n_coarse    : coarse graph size for GNO pooling
    strategy    : subsampling strategy
    """
    import pyvista as pv

    case_name = case_dir.name
    flow = parse_case_name(case_name)

    # Read volume mesh
    vtu_path = next(f for f in case_dir.iterdir()
                    if f.suffix == '.vtu' and 'internal' in f.name)
    mesh = pv.read(str(vtu_path))

    # Read surface (aerofoil) for surface mask
    aerofoil_path = next(f for f in case_dir.iterdir()
                         if 'aerofoil' in f.name and f.suffix == '.vtp')
    surf = pv.read(str(aerofoil_path))

    # Extract fields
    coords     = mesh.points.astype(np.float32)                   # [N, 3]

    # Surface mask via coordinate matching — each aerofoil-patch point must
    # coincide with a volume node. The previous vtkOriginalPointIds route
    # silently produced a garbage mask when that array was absent (its
    # fallback marked the first Ns volume nodes as "surface"); geometry is
    # the ground truth and the KD-tree match is exact and cheap (~1k points).
    from scipy.spatial import cKDTree
    surf_pts = np.asarray(surf.points, dtype=np.float64)
    d_match, j_match = cKDTree(coords[:, :2].astype(np.float64)).query(surf_pts[:, :2])
    match_tol = 1e-5   # metres; node-coincidence, far below any mesh spacing
    if d_match.max() > match_tol:
        raise ValueError(
            f"{case_name}: {int((d_match > match_tol).sum())} aerofoil surface "
            f"points do not coincide with any volume node "
            f"(max distance {d_match.max():.2e} m > {match_tol:.0e}). "
            "Surface/volume meshes appear inconsistent.")
    surface_mask = np.zeros(mesh.n_points, dtype=bool)
    surface_mask[j_match] = True

    U_field    = mesh.point_data['U'].astype(np.float32)           # [N, 3]
    p_field    = mesh.point_data['p'].astype(np.float32)[:, None] # [N, 1]
    nut_field  = mesh.point_data['nut'].astype(np.float32)[:, None]
    impl_dist  = mesh.point_data['implicit_distance'].astype(np.float32)

    # Surface normals + integration weights (for C_L / C_D pressure integral),
    # derived from the signed-distance field on the full mesh before subsampling.
    surf_normal, surf_weight = _surface_geometry(coords, impl_dist, surface_mask)

    all_fields = {
        'U': U_field, 'p': p_field, 'nut': nut_field,
        'implicit_distance': impl_dist,
        'surface_mask': surface_mask.astype(np.float32),
        'surf_normal': surf_normal,           # [N, 3]
        'surf_weight': surf_weight[:, None],  # [N, 1] (keep 2-D for clean indexing)
    }

    # Subsample — always retain the full airfoil surface so the pressure
    # integral used for C_L/C_D is complete, not a random subset.
    coords_s, fields_s, idx = _subsample_mesh(
        coords, all_fields, n_nodes, strategy, rng, force_keep=surface_mask)
    surf_mask_s = fields_s['surface_mask'].astype(bool)

    # Build node features
    nf = _build_node_features(coords_s, fields_s['implicit_distance'],
                               flow, surf_mask_s)

    # Build edges
    ei  = _knn_edges(coords_s, k=k_neighbors)
    ea  = _edge_attr(coords_s, ei)
    cei, cea, n2c = _coarse_graph(coords_s, n_coarse)

    return {
        'coords':            torch.from_numpy(coords_s),
        'node_features':     torch.from_numpy(nf),
        'edge_index':        torch.from_numpy(ei),
        'edge_attr':         torch.from_numpy(ea),
        'coarse_edge_index': torch.from_numpy(cei),
        'coarse_edge_attr':  torch.from_numpy(cea),
        'node_to_coarse':    torch.from_numpy(n2c),
        'targets': {
            'U':   torch.from_numpy(fields_s['U']),    # [N, 3]
            'p':   torch.from_numpy(fields_s['p']),    # [N, 1]
            'nut': torch.from_numpy(fields_s['nut']),  # [N, 1]
        },
        'surf_normal': torch.from_numpy(fields_s['surf_normal']),          # [N, 3]
        'surf_weight': torch.from_numpy(fields_s['surf_weight'][:, 0]),    # [N]
        'flow_params': {k: torch.tensor(v, dtype=torch.float32)
                        for k, v in flow.items()},
        'case_name': case_name,
    }


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class AirFRANSDataset(Dataset):
    """AirFRANS RANS CFD dataset for training the DEPTH CFD surrogate.

    Parameters
    ----------
    data_root   : path to the Dataset/ folder
    n_nodes     : nodes to subsample per case (default 4000)
    split       : 'train' (80%), 'val' (10%), 'test' (10%)
    max_cases   : cap number of cases (for quick testing)
    cache       : keep every loaded sample in RAM (default False). At
                  n_nodes=25000 the full 1000-case set is ~15-20 GB, so this
                  is opt-in; prefer ``cache_dir`` (on-disk) for repeated epochs.
    cache_dir   : directory to store pre-processed .pt files on disk.
                  If set, __getitem__ loads from disk on subsequent runs,
                  eliminating repeated graph-building overhead.
    auto_download : if True, a missing/empty data_root triggers the ~9.3 GB
                  Zenodo download. Off by default so a wrong path fails fast
                  instead of silently kicking off a multi-GB transfer.
    """

    # Disk-cache schema version: bump when the sample dict layout OR the node
    # feature definition changes so stale caches are recomputed instead of
    # silently served. v3: LE/TE features now measured from the airfoil surface
    # (previously domain bbox corners — a bug) and sdf/LE/TE distances
    # normalised by 5 chords instead of the domain diagonal.
    CACHE_SCHEMA = 3

    # Fixed seed for the val carve-out / fallback shuffle: the split must be
    # identical across every train/eval invocation (single source of truth).
    SPLIT_SEED   = 42
    VAL_FRACTION = 0.1

    @staticmethod
    def split_cases(data_root: str | Path, split: str) -> List[Path]:
        """Canonical train/val/test split over case dirs.

        Preferred path — official AirFRANS 'full' task split: if
        ``data_root/manifest.json`` exists (it ships inside Dataset.zip), test
        is exactly the official 200-case ``full_test`` list, and val is a
        seeded 10% carve-out of the official 800-case ``full_train`` list.
        Only this split makes scores comparable to the published leaderboard.

        Fallback (no manifest, e.g. synthetic data): seeded-SHUFFLE 80/10/10.
        A sorted slice would be skewed — case names start with U_inf as a
        string, so lexicographic order correlates with flow conditions and a
        contiguous slice gives train and test different Re/U∞ distributions.
        """
        root = Path(data_root)
        manifest_path = root / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if "full_train" not in manifest or "full_test" not in manifest:
                raise ValueError(
                    f"{manifest_path} exists but lacks 'full_train'/'full_test' "
                    "keys — not an official AirFRANS manifest.")
            if split == 'test':
                names = manifest["full_test"]
            else:
                train_names = list(manifest["full_train"])
                rng   = np.random.default_rng(AirFRANSDataset.SPLIT_SEED)
                order = rng.permutation(len(train_names))
                n_val = max(1, int(round(AirFRANSDataset.VAL_FRACTION * len(train_names))))
                val_ids = set(order[:n_val].tolist())
                if split == 'val':
                    names = [train_names[i] for i in sorted(val_ids)]
                else:
                    names = [n for i, n in enumerate(train_names) if i not in val_ids]
            cases = [root / n for n in names]
            missing = [c.name for c in cases if not c.is_dir()]
            if missing:
                raise FileNotFoundError(
                    f"manifest.json lists {len(missing)} case(s) not present under "
                    f"{root} (first: {missing[:3]}). Dataset incomplete?")
            return cases

        # Fallback: seeded shuffle, then 80/10/10
        all_cases = sorted(p for p in root.iterdir() if p.is_dir())
        rng  = np.random.default_rng(AirFRANSDataset.SPLIT_SEED)
        perm = rng.permutation(len(all_cases))
        shuffled = [all_cases[int(i)] for i in perm]
        n = len(shuffled)
        n_train, val_end = int(0.8 * n), int(0.9 * n)
        if split == 'train':
            return shuffled[:n_train]
        if split == 'val':
            return shuffled[n_train:val_end]
        return shuffled[val_end:]

    def __init__(
        self,
        data_root: str | Path,
        n_nodes:   int  = 4000,
        split:     str  = 'train',
        max_cases: Optional[int] = None,
        cache:     bool = False,   # in-RAM cache off by default (OOM footgun at
                                   # full n_nodes); use cache_dir for persistence.
        cache_dir: Optional[str | Path] = None,
        auto_download: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        is_missing = (not self.data_root.exists() or not self.data_root.is_dir()
                      or len(list(self.data_root.iterdir())) == 0)
        if is_missing:
            if not auto_download:
                raise FileNotFoundError(
                    f"AirFRANS data_root {self.data_root} not found or empty. "
                    "Pass auto_download=True to fetch the ~9.3 GB dataset from "
                    "Zenodo, or run "
                    "`python -c \"from ay.loaders.airfrans import download_dataset; "
                    f"download_dataset('{self.data_root.parent}')\"` first.")
            print(f"Data root {self.data_root} not found or empty. Downloading...")
            download_dataset(self.data_root.parent)
        self.n_nodes   = n_nodes
        self.split     = split
        self.cache     = cache
        self.cache_store: dict = {}
        self.disk_cache_dir = Path(cache_dir) if cache_dir else None

        if self.disk_cache_dir is not None:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)

        self.cases = self.split_cases(self.data_root, split)
        if max_cases is not None:
            self.cases = self.cases[:max_cases]

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.cache and idx in self.cache_store:
            return self.cache_store[idx]

        # Disk cache: load pre-built graph if available
        cache_path = None
        if self.disk_cache_dir is not None:
            cache_path = (self.disk_cache_dir /
                          f"{self.cases[idx].name}_n{self.n_nodes}_v{self.CACHE_SCHEMA}.pt")
            if cache_path.exists():
                sample = torch.load(cache_path, weights_only=False)
                if self.cache:
                    self.cache_store[idx] = sample
                return sample

        rng = np.random.default_rng(idx)
        sample = load_case(self.cases[idx], n_nodes=self.n_nodes,
                           strategy='surface_weighted', rng=rng)

        # Write to disk atomically (tmp + rename) to survive concurrent workers
        if cache_path is not None:
            tmp = cache_path.with_suffix('.tmp')
            try:
                torch.save(sample, tmp)
                tmp.rename(cache_path)
            except (OSError, PermissionError):
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

        if self.cache:
            self.cache_store[idx] = sample

        return sample
