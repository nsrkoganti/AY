"""
evaluate.py — Evaluate a trained AY checkpoint and report benchmark metrics.

CFD (AirFRANS):
    python evaluate.py --physics cfd --checkpoint checkpoints/ay_cfd_best.pt \
        --data_root ./data/airfrans/Dataset --split test --cache_dir ./cache

FEA (structural):
    python evaluate.py --physics fea --checkpoint checkpoints/ay_fea_best.pt \
        --data_dir ./data/processed --split val

Produces — and writes to ``<out>`` as JSON — the metrics that make AY directly
comparable to the published AirFRANS leaderboard (Transolver, GNO, GNOT, …):

  * per-field relative-L2 error      (velocity, pressure, nut)
  * R² per field                     (coefficient of determination)
  * surface pressure relative-L2     (airfoil-surface nodes only)
  * lift-coefficient mean-abs error  (C_L, from the surface pressure integral)
  * Spearman ρ_L                     (rank correlation of predicted vs true C_L)

The architecture is rebuilt from the config stored in the checkpoint, so the
evaluation always matches how the model was trained.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

# Windows consoles default to cp1252 and crash on UTF-8 output; force UTF-8.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

from ay.model   import AYModel
from ay.loaders import AYDataset, AirFRANSDataset, fea_targets
from ay.training.metrics import rel_l2, R2Accumulator, force_coefficients, spearman
from ay.training.utils   import enable_tf32


# Published AirFRANS relative-L2 leaderboard (Transolver, ICML 2024, Table 3) —
# shown for context. Volume/Surf are relative-L2 over the normalised fields.
REFERENCE = {
    "GNO        ": dict(volume=0.0269, surf=0.0405, cl=0.2016, rho=0.9938),
    "MeshGraphNet": dict(volume=0.0214, surf=0.0387, cl=0.2252, rho=0.9945),
    "GraphSAGE  ": dict(volume=0.0087, surf=0.0184, cl=0.1476, rho=0.9964),
    "GNOT       ": dict(volume=0.0049, surf=0.0152, cl=0.1992, rho=0.9942),
    "Transolver ": dict(volume=0.0037, surf=0.0142, cl=0.1030, rho=0.9978),
}

ARCH_KEYS = ("in_dim", "coord_dim", "n_freqs", "d_model", "d_edge",
             "n_gnn_fine", "n_gnn_coarse", "gno_kernel_hidden",
             "n_slices", "n_heads", "n_transolver", "dropout",
             "gumbel_routing", "coord_scale")


def build_model(ckpt: dict, mode: str, device: torch.device,
                overrides: Optional[dict] = None) -> AYModel:
    """Rebuild AYModel from the checkpoint config (CLI overrides win)."""
    ckpt_mode = ckpt.get("mode")
    if ckpt_mode and ckpt_mode != mode:
        raise ValueError(
            f"Checkpoint mode ('{ckpt_mode}') does not match requested physics mode ('{mode}')."
        )
    cfg = dict(ckpt.get("config", {}))
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    kwargs = {k: cfg[k] for k in ARCH_KEYS if k in cfg}
    model = AYModel(mode=mode, **kwargs).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model


# ── CFD evaluation ──────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_cfd(model: AYModel, loader, device: torch.device) -> Dict[str, float]:
    r2 = R2Accumulator()
    ru = rp = rn = rsurf = 0.0
    n = n_surf = 0
    cl_pred, cl_gt = [], []

    for sample in loader:
        n2c_cpu = sample["node_to_coarse"]
        nc  = int(n2c_cpu.max()) + 1     # CPU-side — avoids a GPU sync in GNO
        coords = sample["coords"].to(device)
        nf  = sample["node_features"].to(device)
        ei  = sample["edge_index"].to(device)
        ea  = sample["edge_attr"].to(device)
        cei = sample["coarse_edge_index"].to(device)
        cea = sample["coarse_edge_attr"].to(device)
        n2c = n2c_cpu.to(device)

        U_gt   = sample["targets"]["U"].to(device)
        p_gt   = sample["targets"]["p"].to(device)
        nut_gt = sample["targets"]["nut"].to(device)

        pred = model(coords, nf, ei, ea, cei, cea, n2c, n_coarse=nc)
        u, p, nut = pred["u"], pred["p"], pred["nut"]

        ru += rel_l2(u, U_gt)
        rp += rel_l2(p, p_gt)
        rn += rel_l2(nut, nut_gt)
        r2.update(torch.cat([u, p, nut], dim=-1),
                  torch.cat([U_gt, p_gt, nut_gt], dim=-1))
        n += 1

        # surface pressure error + lift coefficient (pressure integral)
        w = sample["surf_weight"].to(device)
        nrm = sample["surf_normal"].to(device)
        surf = w > 0
        if surf.any():
            rsurf += rel_l2(p[surf], p_gt[surf]); n_surf += 1
            fp = sample["flow_params"]
            u_inf = float(fp["U_inf"]); aoa = float(fp["AoA_deg"])
            cl_p, _ = force_coefficients(p,    nrm, w, u_inf, aoa)
            cl_g, _ = force_coefficients(p_gt, nrm, w, u_inf, aoa)
            cl_pred.append(cl_p); cl_gt.append(cl_g)

    groups = r2.grouped({"u": slice(0, 3), "p": slice(3, 4), "nut": slice(4, 5)})
    cl_pred, cl_gt = np.array(cl_pred), np.array(cl_gt)
    cl_mae = float(np.nanmean(np.abs(cl_pred - cl_gt))) if cl_pred.size else float("nan")

    return {
        "n_cases":      n,
        "rel_l2_U":     ru / max(n, 1),
        "rel_l2_p":     rp / max(n, 1),
        "rel_l2_nut":   rn / max(n, 1),
        "rel_l2_p_surface": rsurf / max(n_surf, 1),
        "r2_U":   groups["u"],
        "r2_p":   groups["p"],
        "r2_nut": groups["nut"],
        "CL_MAE": cl_mae,
        "rho_L":  spearman(cl_pred, cl_gt),
    }


# ── FEA evaluation ──────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_fea(model: AYModel, loader, device: torch.device) -> Dict[str, float]:
    r2 = R2Accumulator()
    rd = rs = 0.0
    n = 0
    for batch in loader:
        n2c_cpu = batch["node_to_coarse"].squeeze(0)
        nc  = int(n2c_cpu.max()) + 1     # CPU-side — avoids a GPU sync in GNO
        nf = batch["node_features"].squeeze(0).to(device)
        coords = nf[:, :3]
        ei  = batch["edge_index"].squeeze(0).to(device)
        ea  = batch["edge_attr"].squeeze(0).to(device)
        cei = batch["coarse_edge_index"].squeeze(0).to(device)
        cea = batch["coarse_edge_attr"].squeeze(0).to(device)
        n2c = n2c_cpu.to(device)
        gt  = fea_targets(batch["targets"].squeeze(0).to(device))

        pred = model(coords, nf, ei, ea, cei, cea, n2c, n_coarse=nc)
        rd += rel_l2(pred[:, :3], gt[:, :3])
        rs += rel_l2(pred[:, 3:], gt[:, 3:])
        r2.update(pred, gt)
        n += 1

    groups = r2.grouped({"disp": slice(0, 3), "stress": slice(3, 9)})
    return {
        "n_cases":        n,
        "rel_l2_disp":    rd / max(n, 1),
        "rel_l2_stress":  rs / max(n, 1),
        "r2_disp":        groups["disp"],
        "r2_stress":      groups["stress"],
    }


# ── CLI ──────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate an AY checkpoint")
    ap.add_argument("--physics",    choices=["fea", "cfd"], default="cfd")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split",      default="test", choices=["train", "val", "test"])
    ap.add_argument("--out",        default=None, help="JSON path (default: <ckpt>_eval_<split>.json)")
    # CFD data
    ap.add_argument("--data_root",  default="./data/airfrans/Dataset")
    ap.add_argument("--n_nodes",    type=int, default=25000)
    ap.add_argument("--cache_dir",  default=None)
    ap.add_argument("--max_cases",  type=int, default=None)
    # FEA data
    ap.add_argument("--data_dir",   default="./data/processed")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        enable_tf32()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    print(f"Loaded {args.checkpoint} (epoch {ckpt.get('epoch', '?')})")
    model = build_model(ckpt, args.physics, device)
    print(f"Model: {model.n_params():,} params, mode={args.physics}, split={args.split}")

    if args.physics == "cfd":
        from torch.utils.data import DataLoader
        ds = AirFRANSDataset(args.data_root, n_nodes=args.n_nodes, split=args.split,
                             cache=False, cache_dir=args.cache_dir, max_cases=args.max_cases)
        loader = DataLoader(ds, batch_size=None, shuffle=False, num_workers=0)
        results = evaluate_cfd(model, loader, device)
    else:
        from torch.utils.data import DataLoader, Subset
        ds = AYDataset(data_dir=args.data_dir)
        cfg = ckpt.get("config", {})
        n_train = cfg.get("n_train", 120)
        n_val   = cfg.get("n_val", 20)
        n       = len(ds)
        
        if args.split == "train":
            ids = list(range(0, min(n_train, n)))
        elif args.split == "val":
            ids = list(range(n_train, min(n_train + n_val, n)))
        else:  # test
            ids = list(range(n_train + n_val, n))
            
        if not ids:
            # A warning here would fall through to a report of 0.000% rel-L2
            # over zero cases — indistinguishable from a perfect score.
            sys.exit(f"FEA split '{args.split}' is empty: dataset has {n} cases, "
                     f"checkpoint config expects n_train={n_train} + n_val={n_val}. "
                     "Point --data_dir at the dataset the checkpoint was trained on.")

        loader = DataLoader(Subset(ds, ids), batch_size=1, shuffle=False, num_workers=0)
        results = evaluate_fea(model, loader, device)

    # ── report ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 56)
    print(f"  AY  -  {args.physics.upper()}  -  {args.split}  ({results['n_cases']} cases)")
    print("=" * 56)
    for k, v in results.items():
        if k == "n_cases":
            continue
        if k.startswith("rel_l2"):
            print(f"  {k:22s} {v*100:8.3f} %")
        elif k.startswith("r2"):
            print(f"  {k:22s} {v:8.4f}")
        else:
            print(f"  {k:22s} {v:8.4f}")

    if args.physics == "cfd":
        print("\n  Reference (Transolver paper, AirFRANS Table 3) — rel-L2:")
        print(f"  {'model':12s} {'volume':>8s} {'surf':>8s} {'C_L err':>8s} {'rho_L':>8s}")
        for name, m in REFERENCE.items():
            print(f"  {name:12s} {m['volume']:8.4f} {m['surf']:8.4f} {m['cl']:8.4f} {m['rho']:8.4f}")
        print("\n  Note: 'volume' there is normalised rel-L2 over ALL fields combined;")
        print("  AY's per-field rel-L2 and C_L MAE / rho_L above are the comparable rows.")

    out_path = Path(args.out) if args.out else \
        Path(args.checkpoint).with_name(Path(args.checkpoint).stem + f"_eval_{args.split}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved metrics -> {out_path}")


if __name__ == "__main__":
    main()
