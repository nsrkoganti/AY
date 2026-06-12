"""
ay/loaders/dataset.py — Dataset loader for FEA cases (NPZ format).

Expects each case to be a subdirectory under data_dir containing:
    node_features.npz    [N, 21]
    physics_targets.npz  [S, N, 29]  or  [N, 29]
    graph_edges.npz      edge_index [2, E], edge_attr [E, 7]
    load_schedule.npz    [S, 3]
    metadata.json        (optional)

Also handles a simple coarse graph: if coarse_edge_index is not in the NPZ,
it builds one by scatter-clustering nodes into 256 supernodes.
"""

from __future__ import annotations

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional
from pathlib import Path


# ── FEA target schema ─────────────────────────────────────────────────────────
# physics_targets.npz holds a [N, 29] (or [S, N, 29]) tensor whose columns are:
#   0:3    displacement (ux, uy, uz)           ← supervised
#   3      displacement magnitude              ← skipped (derivable, not an output)
#   4:10   stress tensor (σxx σyy σzz σxy σyz σzx) ← supervised
#   10:29  strains / derived fields            ← unused by the surrogate
# The model predicts the 9 columns disp[3] + stress[6]. Centralising the slice
# here (instead of the bare ``cat([t[:, :3], t[:, 4:10]])`` that was duplicated
# across train.py / evaluate.py / tests) means the column layout is documented
# and validated in exactly one place.
FEA_DISP_COLS  = slice(0, 3)
FEA_STRESS_COLS = slice(4, 10)
FEA_MIN_WIDTH  = 10   # last supervised column (stress) ends at index 10


def fea_targets(t: torch.Tensor) -> torch.Tensor:
    """Extract the 9 supervised FEA outputs (disp[3] + stress[6]) from a raw
    ``physics_targets`` tensor.

    Accepts ``[N, C]`` or a ``[S, N, C]`` load-step series (the final step is
    taken). Validates the column width before slicing so a schema change fails
    loudly here rather than silently producing a mis-aligned target.
    """
    if t.dim() == 3:                       # [S, N, C] → final load step
        t = t[-1]
    if t.dim() != 2:                       # 1-D / 4-D would slice the wrong axis
        raise ValueError(
            f"FEA targets must be [N, C] or [S, N, C]; got a {t.dim()}-D tensor "
            f"of shape {tuple(t.shape)}.")
    if t.shape[-1] < FEA_MIN_WIDTH:
        raise ValueError(
            f"FEA targets have width {t.shape[-1]}, expected >= {FEA_MIN_WIDTH} "
            f"(cols {FEA_DISP_COLS} disp + {FEA_STRESS_COLS} stress). "
            "The physics_targets.npz schema may have changed.")
    return torch.cat([t[:, FEA_DISP_COLS], t[:, FEA_STRESS_COLS]], dim=-1)


def _build_coarse_graph(
    coords:   torch.Tensor,   # [N, 3]
    n_coarse: int,
) -> tuple:
    """Build a SPATIAL coarse graph: stride-picked supernodes, nearest-supernode
    assignment via KD-tree, k-NN(6) coarse edges. Index-based clustering would
    produce meaningless geometry when the mesh node ordering isn't spatially
    coherent.

    Returns (coarse_edge_index [Ec,2], coarse_edge_attr [Ec,7], node_to_coarse [N]).
    """
    from scipy.spatial import cKDTree

    c  = coords.cpu().numpy()
    N  = c.shape[0]
    Nc = min(n_coarse, N)
    stride = max(N // Nc, 1)
    cidx   = np.arange(0, N, stride)[:Nc]
    Nc     = len(cidx)

    # assign each fine node to its nearest supernode (spatial, not by index)
    tree   = cKDTree(c[cidx])
    _, n2c = tree.query(c)                                    # [N]

    # coarse edges: k-NN(6) over supernodes, bidirectional, deduplicated
    k_c = min(6, Nc - 1)
    if k_c >= 1:
        _, nbr = tree.query(c[cidx], k=k_c + 1)               # [Nc, k_c+1] col0=self
        nbr = np.atleast_2d(nbr)
        src = np.repeat(np.arange(Nc), k_c)
        dst = nbr[:, 1:].ravel()
        all_src = np.concatenate([src, dst]).astype(np.int64)
        all_dst = np.concatenate([dst, src]).astype(np.int64)
        key = np.unique(all_src * Nc + all_dst)
        cei = np.stack([key // Nc, key % Nc], axis=1)
    else:
        cei = np.zeros((0, 2), dtype=np.int64)

    # edge attr: dx, dy, dz, len, len_norm, 0, 0
    if len(cei) > 0:
        cc      = c[cidx]
        diff    = cc[cei[:, 1]] - cc[cei[:, 0]]
        length  = np.linalg.norm(diff, axis=-1, keepdims=True)
        max_len = length.max() + 1e-8
        cea = np.concatenate([diff, length, length / max_len,
                              np.zeros((len(cei), 2))], axis=-1).astype(np.float32)
    else:
        cea = np.zeros((0, 7), dtype=np.float32)

    return (torch.from_numpy(cei),
            torch.from_numpy(cea),
            torch.from_numpy(n2c.astype(np.int64)))


class AYDataset(Dataset):
    """
    Parameters
    ----------
    data_dir  : root directory; each subdirectory is one design case
    case_ids  : optional list of subdirectory names to use (default: all)
    n_coarse  : number of coarse supernodes (default 256)
    """

    def __init__(
        self,
        data_dir: str,
        case_ids: Optional[List[str]] = None,
        n_coarse: int = 256,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.n_coarse = n_coarse

        if case_ids is not None:
            self.cases = [self.data_dir / c for c in case_ids]
        else:
            self.cases = sorted(
                [p for p in self.data_dir.iterdir() if p.is_dir()]
            )

        if len(self.cases) == 0:
            raise RuntimeError(f"No case directories found in {data_dir}")

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        case_dir = self.cases[idx]

        # ── node features ──────────────────────────────────────────────
        nf = np.load(case_dir / "node_features.npz")
        node_features = torch.from_numpy(nf["node_features"].astype(np.float32))  # [N, 21]

        # ── targets ────────────────────────────────────────────────────
        tf = np.load(case_dir / "physics_targets.npz")
        targets = torch.from_numpy(tf["targets"].astype(np.float32))   # [S, N, 29] or [N, 29]

        # ── edges ──────────────────────────────────────────────────────
        ef = np.load(case_dir / "graph_edges.npz")
        edge_index = torch.from_numpy(ef["edge_index"].astype(np.int64))   # [2, E] or [E, 2]
        edge_attr  = torch.from_numpy(ef["edge_attr"].astype(np.float32))  # [E, 7]

        # normalise edge_index to [E, 2]. graph_edges stores it in PyG [2, E]
        # layout; key off the edge count from edge_attr so a genuine 2-edge graph
        # (shape [2, 2]) isn't mis-transposed by a bare shape[0] == 2 test.
        E = edge_attr.shape[0]
        if edge_index.shape == (2, E) and E != 2:
            edge_index = edge_index.t().contiguous()
        elif edge_index.shape != (E, 2):
            raise ValueError(
                f"edge_index shape {tuple(edge_index.shape)} is neither [E, 2] "
                f"nor [2, E] for E={E} edges (from edge_attr).")

        # ── coarse graph ────────────────────────────────────────────────
        if "coarse_edge_index" in ef:
            cei = torch.from_numpy(ef["coarse_edge_index"].astype(np.int64))
            cea = torch.from_numpy(ef["coarse_edge_attr"].astype(np.float32))
            n2c = torch.from_numpy(ef["node_to_coarse"].astype(np.int64))
            Ec = cea.shape[0]
            if cei.shape == (2, Ec) and Ec != 2:
                cei = cei.t().contiguous()
            elif cei.shape != (Ec, 2):
                raise ValueError(
                    f"coarse_edge_index shape {tuple(cei.shape)} is neither "
                    f"[Ec, 2] nor [2, Ec] for Ec={Ec} edges (from coarse_edge_attr).")
        else:
            # build a spatial coarse graph on the fly
            coords        = node_features[:, :3]
            cei, cea, n2c = _build_coarse_graph(coords, self.n_coarse)

        return {
            "node_features":    node_features,
            "targets":          targets,
            "edge_index":       edge_index,
            "edge_attr":        edge_attr,
            "coarse_edge_index": cei,
            "coarse_edge_attr":  cea,
            "node_to_coarse":   n2c,
            "case_name":        case_dir.name,
        }
