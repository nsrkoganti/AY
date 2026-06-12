"""
train.py — AY model training entry point.

FEA (structural):
    python train.py --physics fea --data_dir ./data/processed

AirFRANS (CFD):
    python train.py --physics cfd --data_root ./data/airfrans/Dataset --cache_dir ./cache

Smoke test:
    python train.py --physics cfd --data_root ./data/airfrans/Dataset --epochs 5 --max_cases 8

Resume (model + optimizer + scheduler + best-so-far all restored):
    python train.py --physics cfd --data_root ./data/airfrans/Dataset --checkpoint checkpoints/ay_cfd_latest.pt

Industrial-standard features
----------------------------
* R² + per-field relative-L2 validation metrics (matching the AirFRANS report).
* Early stopping (``--patience``) and non-finite-loss guards.
* Per-epoch metrics history (JSONL) + timestamped logfile + saved config.
* CFD target standardisation (head predicts ~O(1); model denormalises).
* Optional bf16 mixed precision (``--amp``) and deterministic mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

# Windows consoles default to cp1252 and crash on UTF-8 output; force UTF-8.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from ay import defaults as D
from ay.model    import AYModel
from ay.training import (
    AYConfig, AYCFDConfig,
    rel_l2 as rel_l2_field, R2Accumulator,
    set_seed, enable_tf32, EarlyStopper, RunLogger, save_checkpoint, count_parameters,
    setup_ddp, cleanup_ddp,
)
from ay.loaders  import AYDataset, AirFRANSDataset, fea_targets


# ── Losses ────────────────────────────────────────────────────────────────────

def sigma_loss(pred: torch.Tensor, gt: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """σ-normalised MSE for FEA fields (each component divided by its std)."""
    return ((pred - gt) / std.clamp(min=1e-8)).pow(2).mean()


def rel_l2(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Differentiable relative L2 (scale-invariant per case)."""
    return torch.linalg.vector_norm(pred - gt) / (torch.linalg.vector_norm(gt) + 1e-8)


def cfd_loss(pred: dict, U_gt, p_gt, nut_gt,
             pressure_weight: float, nut_weight: float) -> torch.Tensor:
    return (rel_l2(pred["u"],   U_gt) +
            pressure_weight * rel_l2(pred["p"],   p_gt) +
            nut_weight      * rel_l2(pred["nut"], nut_gt))


# ── FEA data helpers ────────────────────────────────────────────────────────────

def fea_output_stats(dataset, n_train: int, device: torch.device):
    all_out = []
    for i in range(min(n_train, len(dataset))):
        all_out.append(fea_targets(dataset[i]["targets"]))
    stacked = torch.cat(all_out, dim=0)
    # correction=0 (population std) so a single-case dataset returns 0.0
    # instead of NaN; set_output_norm clamps zeros to 1e-8 downstream.
    return stacked.mean(0).to(device), stacked.std(0, correction=0).to(device)


def fea_extract(batch: dict, device: torch.device):
    # DataLoader(batch_size=1) collation adds a leading batch dim — strip it
    # BEFORE slicing, otherwise [:, :3] cuts the node dimension, not features.
    # non_blocking=True overlaps H2D copies with compute when the loader pins
    # memory (no-op on CPU).
    n2c_cpu = batch["node_to_coarse"].squeeze(0)
    nc  = int(n2c_cpu.max()) + 1        # on the CPU tensor — no GPU sync later
    nf  = batch["node_features"].squeeze(0).to(device, non_blocking=True)  # [N, 21]
    coords = nf[:, :3]                                       # [N, 3]
    ei  = batch["edge_index"].squeeze(0).to(device, non_blocking=True)
    ea  = batch["edge_attr"].squeeze(0).to(device, non_blocking=True)
    cei = batch["coarse_edge_index"].squeeze(0).to(device, non_blocking=True)
    cea = batch["coarse_edge_attr"].squeeze(0).to(device, non_blocking=True)
    n2c = n2c_cpu.to(device, non_blocking=True)
    gt  = fea_targets(batch["targets"].squeeze(0).to(device, non_blocking=True))  # [N, 9]
    return coords, nf, ei, ea, cei, cea, n2c, nc, gt


# ── CFD data helpers ────────────────────────────────────────────────────────────

def cfd_extract(sample: dict, device: torch.device):
    n2c_cpu = sample["node_to_coarse"]
    nc     = int(n2c_cpu.max()) + 1     # on the CPU tensor — no GPU sync later
    coords = sample["coords"].to(device, non_blocking=True)
    nf     = sample["node_features"].to(device, non_blocking=True)
    ei     = sample["edge_index"].to(device, non_blocking=True)
    ea     = sample["edge_attr"].to(device, non_blocking=True)
    cei    = sample["coarse_edge_index"].to(device, non_blocking=True)
    cea    = sample["coarse_edge_attr"].to(device, non_blocking=True)
    n2c    = n2c_cpu.to(device, non_blocking=True)
    U_gt   = sample["targets"]["U"].to(device, non_blocking=True)    # [N, 3]
    p_gt   = sample["targets"]["p"].to(device, non_blocking=True)    # [N, 1]  (kinematic p/ρ)
    nut_gt = sample["targets"]["nut"].to(device, non_blocking=True)  # [N, 1]
    return coords, nf, ei, ea, cei, cea, n2c, nc, U_gt, p_gt, nut_gt


def cfd_stats_cache_path(out_dir: str | Path, dataset, n_cases: int, max_cases: int | None) -> Path:
    """Fingerprint the stats cache by the dataset slice that produced it."""
    case_paths = getattr(dataset, "cases", None)
    if case_paths is not None:
        case_token = [str(Path(p).resolve()) for p in case_paths[:n_cases]]
    else:
        case_token = [dataset.__class__.__qualname__, str(len(dataset))]
    meta = {
        "schema": 1,
        "data_root": str(getattr(dataset, "data_root", "")),
        "split": getattr(dataset, "split", "train"),
        "n_nodes": getattr(dataset, "n_nodes", None),
        "n_cases": min(n_cases, len(dataset)),
        "max_cases": max_cases,
        "cases": case_token,
    }
    digest = hashlib.sha1(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
    return Path(out_dir) / f"cfd_field_stats_{digest}.pt"


def cfd_field_stats(dataset, n_cases: int, cache_path: Path, logger: RunLogger):
    """Streaming per-field mean/std over a subset of training cases.

    Cached to disk so it is computed once. Used to standardise the CFD targets:
    the head then predicts ~O(1) values and starts by predicting the mean field
    (the same output-conditioning trick that fixed the FEA stress collapse).
    """
    if cache_path.exists():
        logger.info(f"Loaded CFD field stats from {cache_path}")
        return torch.load(cache_path)

    n = min(n_cases, len(dataset))
    logger.info(f"Computing CFD target stats over {n} cases ...")
    sums   = {"u": torch.zeros(3, dtype=torch.float64), "p": torch.zeros(1, dtype=torch.float64), "nut": torch.zeros(1, dtype=torch.float64)}
    sqs    = {"u": torch.zeros(3, dtype=torch.float64), "p": torch.zeros(1, dtype=torch.float64), "nut": torch.zeros(1, dtype=torch.float64)}
    counts = {"u": 0, "p": 0, "nut": 0}
    for i in range(n):
        s = dataset[i]["targets"]
        for key, t in (("u", s["U"]), ("p", s["p"]), ("nut", s["nut"])):
            t = t.reshape(-1, t.shape[-1]).double()
            sums[key]   += t.sum(0)
            sqs[key]    += (t * t).sum(0)
            counts[key] += t.shape[0]

    stats = {}
    for key in ("u", "p", "nut"):
        mean = sums[key] / counts[key]
        var  = sqs[key] / counts[key] - mean * mean
        std  = var.clamp(min=1e-12).sqrt()
        stats[key] = (mean.float(), std.float())
        logger.info(f"  {key}: mean={mean.numpy()}  std={std.numpy()}")
    torch.save(stats, cache_path)
    return stats


# ── FEA training ─────────────────────────────────────────────────────────────

def run_fea(cfg: AYConfig, args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        enable_tf32()
    logger = RunLogger(cfg.out_dir, "ay_fea")
    logger.save_config(cfg, "ay_fea")
    logger.info(f"device={device}  data={cfg.data_dir}")

    dataset = AYDataset(data_dir=cfg.data_dir)
    n       = len(dataset)
    t_ids   = list(range(0, min(cfg.n_train, n)))
    v_ids   = list(range(cfg.n_train, min(cfg.n_train + cfg.n_val, n)))
    if not v_ids:
        raise RuntimeError(
            f"FEA validation split is empty: dataset has {n} cases, "
            f"n_train={cfg.n_train}, n_val={cfg.n_val}. "
            "An empty val split would make checkpoint selection and early "
            "stopping meaningless. Add more cases or reduce n_train.")
    pin = device.type == "cuda"      # pinned host memory → async H2D copies
    train_loader = DataLoader(Subset(dataset, t_ids), batch_size=1, shuffle=True,
                              num_workers=0, pin_memory=pin)
    val_loader   = DataLoader(Subset(dataset, v_ids), batch_size=1, shuffle=False,
                              num_workers=0, pin_memory=pin)

    out_mean, out_std = fea_output_stats(dataset, cfg.n_train, device)

    model = AYModel(
        in_dim=cfg.in_dim, coord_dim=cfg.coord_dim, n_freqs=cfg.n_freqs,
        d_model=cfg.d_model, d_edge=cfg.d_edge,
        n_gnn_fine=cfg.n_gnn_fine, n_gnn_coarse=cfg.n_gnn_coarse,
        gno_kernel_hidden=cfg.gno_kernel_hidden,
        n_slices=cfg.n_slices, n_heads=cfg.n_heads, n_transolver=cfg.n_transolver,
        mode='fea', dropout=cfg.dropout, gumbel_routing=cfg.gumbel_routing,
    ).to(device)
    model.set_output_norm(out_mean, out_std)
    logger.info(f"parameters: {count_parameters(model)['trainable']:,} trainable")

    # base_model is the checkpoint reference: torch.compile wraps the module
    # and prefixes its state_dict keys with '_orig_mod.', which would break
    # strict loading into an uncompiled model. Parameters are shared, so
    # saving/loading through base_model is exact either way.
    base_model = model
    if getattr(args, "compile", False):
        model = torch.compile(model, dynamic=True)
        logger.info("torch.compile enabled (dynamic=True)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.01)
    stopper   = EarlyStopper(args.patience, args.min_delta)

    start_epoch, best_val = 1, float("inf")
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        ckpt_mode = ckpt.get("mode")
        if ckpt_mode and ckpt_mode != "fea":
            raise ValueError(f"Checkpoint mode ('{ckpt_mode}') does not match training mode ('fea').")
        base_model.load_state_dict(ckpt["model_state"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "stopper_state" in ckpt:
            stopper.load_state_dict(ckpt["stopper_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val    = ckpt.get("best_val", ckpt.get("val_loss", float("inf")))
        logger.info(f"resumed from epoch {start_epoch - 1}  (best_val={best_val:.4f})")

    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        train_loss, n_bad = 0.0, 0
        for batch in train_loader:
            coords, nf, ei, ea, cei, cea, n2c, nc, gt = fea_extract(batch, device)
            pred = model(coords, nf, ei, ea, cei, cea, n2c, n_coarse=nc)
            loss = (sigma_loss(pred[:, :3], gt[:, :3], out_std[:3]) +
                    cfg.stress_weight * sigma_loss(pred[:, 3:], gt[:, 3:], out_std[3:]))
            if not torch.isfinite(loss):
                n_bad += 1; optimizer.zero_grad(); continue
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= max(len(train_loader), 1)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        r2 = R2Accumulator()
        with torch.no_grad():
            for batch in val_loader:
                coords, nf, ei, ea, cei, cea, n2c, nc, gt = fea_extract(batch, device)
                pred = model(coords, nf, ei, ea, cei, cea, n2c, n_coarse=nc)
                val_loss += (sigma_loss(pred[:, :3], gt[:, :3], out_std[:3]) +
                             cfg.stress_weight * sigma_loss(pred[:, 3:], gt[:, 3:], out_std[3:])).item()
                r2.update(pred, gt)
        val_loss /= max(len(val_loader), 1)
        g = r2.grouped({"disp": slice(0, 3), "stress": slice(3, 9)})

        logger.info(f"epoch {epoch:4d}/{cfg.epochs}  train={train_loss:.4f}  val={val_loss:.4f}  "
                    f"R2_disp={g['disp']:.4f}  R2_stress={g['stress']:.4f}"
                    + ("  [non-finite skipped]" if n_bad else ""))
        is_best = val_loss < best_val
        best_val = min(best_val, val_loss)
        logger.metrics({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "r2_disp": g["disp"], "r2_stress": g["stress"], "best_val": best_val})

        should_stop = stopper.step(val_loss)   # step BEFORE saving so the
        payload = {"epoch": epoch, "mode": "fea", "model_state": base_model.state_dict(),
                   "optimizer_state": optimizer.state_dict(),
                   "scheduler_state": scheduler.state_dict(),
                   "stopper_state": stopper.state_dict(),  # checkpointed state is exact
                   "val_loss": val_loss, "best_val": best_val, "config": asdict(cfg)}
        save_checkpoint(os.path.join(cfg.out_dir, "ay_fea_latest.pt"), payload)
        if is_best:
            save_checkpoint(os.path.join(cfg.out_dir, "ay_fea_best.pt"), payload)
            logger.info(f"  -> best: {best_val:.4f}")
        if should_stop:
            logger.info(f"early stop at epoch {epoch} (no improvement in {args.patience})")
            break

    logger.info(f"done. best val: {best_val:.4f}")


# ── CFD training ──────────────────────────────────────────────────────────────

def run_cfd(cfg: AYCFDConfig, args) -> None:
    # ── Distributed setup ──────────────────────────────────────────────
    # setup_ddp() reads RANK/LOCAL_RANK/WORLD_SIZE set by torchrun.
    # world_size == 1 means single-process (plain `python train.py`);
    # all dist.* calls below are guarded by `if world_size > 1`.
    rank, local_rank, world_size, device = setup_ddp()
    is_main = (rank == 0)

    if device.type == "cuda":
        enable_tf32()

    # Logger and config dump: rank 0 only — avoid N identical files.
    if is_main:
        logger = RunLogger(cfg.out_dir, "ay_cfd")
        logger.save_config(cfg, "ay_cfd")
        logger.info(f"device={device}  world_size={world_size}  "
                    f"data={cfg.data_root}  n_nodes={cfg.n_nodes}  amp={args.amp}")
    else:
        logger = None

    def _log(msg: str) -> None:
        if is_main:
            logger.info(msg)  # type: ignore[union-attr]

    # ── Datasets ───────────────────────────────────────────────────────
    # In-memory caching OFF (each worker would copy ~15-20 GB at n_nodes=25k);
    # use --cache_dir (disk cache) for fast epochs instead.
    auto_dl = getattr(args, "auto_download", False)
    train_ds = AirFRANSDataset(cfg.data_root, n_nodes=cfg.n_nodes, split='train',
                               cache=False, cache_dir=cfg.cache_dir, max_cases=args.max_cases,
                               auto_download=auto_dl)
    val_ds   = AirFRANSDataset(cfg.data_root, n_nodes=cfg.n_nodes, split='val',
                               cache=False, cache_dir=cfg.cache_dir, max_cases=args.max_cases,
                               auto_download=auto_dl)
    if len(val_ds) == 0:
        raise RuntimeError(
            f"CFD validation split is empty (data_root={cfg.data_root}). "
            "An empty val split would make checkpoint selection and early "
            "stopping meaningless. Check that the dataset has enough cases.")

    # ── Field stats: rank 0 computes, all ranks receive ────────────────
    # Computing on every rank in parallel would cause concurrent writes to the
    # same cache file (and wasted CPU — 800 VTU reads × world_size).
    if is_main:
        stats_path = cfd_stats_cache_path(cfg.out_dir, train_ds, args.n_stats, args.max_cases)
        stats = cfd_field_stats(train_ds, args.n_stats, stats_path, logger)
    else:
        stats = None
    if world_size > 1:
        import torch.distributed as dist
        obj = [stats]
        dist.broadcast_object_list(obj, src=0)   # pickles CPU tensors; fine for ~6 floats
        stats = obj[0]

    # ── DataLoaders ────────────────────────────────────────────────────
    # DistributedSampler splits the dataset across ranks so each rank sees
    # a disjoint subset of cases per epoch. With batch_size=None and
    # variable-size graphs we can't stack samples, so each rank processes
    # one case at a time; the DDP all_reduce averages gradients across ranks.
    pin = device.type == "cuda"
    if world_size > 1:
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size,
                                           rank=rank, shuffle=True)
        val_sampler   = DistributedSampler(val_ds,   num_replicas=world_size,
                                           rank=rank, shuffle=False)
    else:
        train_sampler = val_sampler = None

    train_kw: dict = dict(pin_memory=pin)
    if cfg.num_workers > 0:
        train_kw.update(persistent_workers=True, prefetch_factor=4)
    train_loader = DataLoader(train_ds, batch_size=None,
                              sampler=train_sampler, shuffle=(train_sampler is None),
                              num_workers=cfg.num_workers, **train_kw)
    val_loader   = DataLoader(val_ds, batch_size=None,
                              sampler=val_sampler, shuffle=False,
                              num_workers=0, pin_memory=pin)

    # ── Model ──────────────────────────────────────────────────────────
    model = AYModel(
        in_dim=cfg.in_dim, coord_dim=cfg.coord_dim, n_freqs=cfg.n_freqs,
        d_model=cfg.d_model, d_edge=cfg.d_edge,
        n_gnn_fine=cfg.n_gnn_fine, n_gnn_coarse=cfg.n_gnn_coarse,
        gno_kernel_hidden=cfg.gno_kernel_hidden,
        n_slices=cfg.n_slices, n_heads=cfg.n_heads, n_transolver=cfg.n_transolver,
        mode='cfd', dropout=cfg.dropout, gumbel_routing=cfg.gumbel_routing,
        coord_scale=cfg.coord_scale,
    ).to(device)
    _log(f"parameters: {count_parameters(model)['trainable']:,} trainable")

    model.set_cfd_norm({k: (m.to(device), s.to(device)) for k, (m, s) in stats.items()})

    # base_model: checkpoint reference that bypasses DDP and compile key prefixes.
    # DDP prefixes state_dict keys with nothing (it shares the underlying module),
    # but torch.compile adds '_orig_mod.' — saving through base_model avoids both.
    base_model = model
    if world_size > 1:
        from torch.nn.parallel import DistributedDataParallel as _DDP
        model = _DDP(base_model, device_ids=[local_rank])
    if getattr(args, "compile", False):
        model = torch.compile(model, dynamic=True)
        _log("torch.compile enabled (dynamic=True)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_lambda(ep: int) -> float:
        if cfg.warmup_epochs > 0 and ep < cfg.warmup_epochs:
            return (ep + 1) / cfg.warmup_epochs
        t = (ep - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    stopper   = EarlyStopper(args.patience, args.min_delta)

    amp_dtype = torch.bfloat16
    dev_type  = "cuda" if device.type == "cuda" else "cpu"

    start_epoch, best_val = 1, float("inf")
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        ckpt_mode = ckpt.get("mode")
        if ckpt_mode and ckpt_mode != "cfd":
            raise ValueError(f"Checkpoint mode ('{ckpt_mode}') does not match training mode ('cfd').")
        base_model.load_state_dict(ckpt["model_state"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "stopper_state" in ckpt:
            stopper.load_state_dict(ckpt["stopper_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val    = ckpt.get("best_val", ckpt.get("val_loss", float("inf")))
        _log(f"resumed from epoch {start_epoch - 1}  (best_val={best_val:.4f})")

    accum    = cfg.accum_steps
    _t_start = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        # ── Train ──────────────────────────────────────────────────────
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)   # different shuffle per epoch on each rank
        model.train()
        train_loss, n_bad = 0.0, 0
        optimizer.zero_grad()
        pending = False
        accum_count = 0
        for step, sample in enumerate(train_loader):
            coords, nf, ei, ea, cei, cea, n2c, nc, U_gt, p_gt, nut_gt = cfd_extract(sample, device)
            with torch.autocast(device_type=dev_type, dtype=amp_dtype, enabled=args.amp):
                pred = model(coords, nf, ei, ea, cei, cea, n2c, n_coarse=nc)
                loss = cfd_loss(pred, U_gt, p_gt, nut_gt, cfg.pressure_weight, cfg.nut_weight)
            if not torch.isfinite(loss):
                n_bad += 1
                # Use zero loss instead of `continue`: with DDP, every rank must
                # call backward() the same number of times per optimizer step window
                # or NCCL will deadlock (different ranks may get non-finite on
                # different cases). Zero grad contribution is harmless and keeps
                # all ranks in lock-step. On single-GPU this is also fine.
                loss = loss * 0
            loss.backward()
            accum_count += 1
            pending = True
            if accum_count >= accum:
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.mul_(1.0 / accum_count)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step(); optimizer.zero_grad(); pending = False; accum_count = 0
            train_loss += loss.item()
        if pending:                            # flush leftover grads at epoch end
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(1.0 / accum_count)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step(); optimizer.zero_grad()
        train_loss /= max(len(train_loader), 1)
        scheduler.step()

        # All-reduce train_loss across ranks for consistent logging.
        if world_size > 1:
            import torch.distributed as dist
            tl = torch.tensor(train_loss, dtype=torch.float64, device=device)
            dist.all_reduce(tl, op=dist.ReduceOp.AVG)
            train_loss = tl.item()

        # ── Validate ───────────────────────────────────────────────────
        # All ranks validate their slice of val_ds in parallel (DistributedSampler
        # gives each rank a disjoint subset), then all_reduce to get global metrics.
        model.eval()
        val_u = val_p = val_nut = 0.0
        r2 = R2Accumulator()
        with torch.no_grad():
            for sample in val_loader:
                coords, nf, ei, ea, cei, cea, n2c, nc, U_gt, p_gt, nut_gt = cfd_extract(sample, device)
                pred = model(coords, nf, ei, ea, cei, cea, n2c, n_coarse=nc)
                val_u   += rel_l2_field(pred["u"],   U_gt)
                val_p   += rel_l2_field(pred["p"],   p_gt)
                val_nut += rel_l2_field(pred["nut"], nut_gt)
                r2.update(torch.cat([pred["u"], pred["p"], pred["nut"]], dim=-1),
                          torch.cat([U_gt, p_gt, nut_gt], dim=-1))

        if world_size > 1:
            import torch.distributed as dist
            nv_local = len(val_loader)
            mv = torch.tensor([val_u, val_p, val_nut, float(nv_local)],
                              dtype=torch.float64, device=device)
            dist.all_reduce(mv, op=dist.ReduceOp.SUM)
            total_nv = max(int(mv[3].item()), 1)
            val_u   = mv[0].item() / total_nv
            val_p   = mv[1].item() / total_nv
            val_nut = mv[2].item() / total_nv
            r2.reduce_(device)    # all_reduce the R² accumulators in-place
        else:
            total_nv = max(len(val_loader), 1)
            val_u /= total_nv; val_p /= total_nv; val_nut /= total_nv

        val_loss = val_u + cfg.pressure_weight * val_p + cfg.nut_weight * val_nut
        g = r2.grouped({"u": slice(0, 3), "p": slice(3, 4), "nut": slice(4, 5)})

        # ── Logging + checkpoint: rank 0 only ──────────────────────────
        is_best   = val_loss < best_val
        best_val  = min(best_val, val_loss)

        if is_main:
            logger.epoch_row(                                                 # type: ignore[union-attr]
                epoch=epoch, total=cfg.epochs, train_loss=train_loss,
                val_u=val_u, val_p=val_p, val_nut=val_nut,
                r2_u=g["u"], r2_p=g["p"], lr=scheduler.get_last_lr()[0],
                t_start=_t_start, is_best=is_best, n_bad=n_bad)
            logger.metrics({"epoch": epoch, "train_loss": train_loss,        # type: ignore[union-attr]
                            "val_U": val_u, "val_p": val_p, "val_nut": val_nut,
                            "r2_U": g["u"], "r2_p": g["p"], "r2_nut": g["nut"],
                            "lr": scheduler.get_last_lr()[0], "best_val": best_val})

        # Early stop: rank 0 evaluates, decision broadcast so all ranks exit together.
        should_stop = False
        if is_main:
            should_stop = stopper.step(val_loss)
        if world_size > 1:
            import torch.distributed as dist
            stop_t = torch.tensor(int(should_stop), dtype=torch.int32, device=device)
            dist.broadcast(stop_t, src=0)
            should_stop = bool(stop_t.item())

        if is_main:
            payload = {"epoch": epoch, "mode": "cfd", "model_state": base_model.state_dict(),
                       "optimizer_state": optimizer.state_dict(),
                       "scheduler_state": scheduler.state_dict(),
                       "stopper_state": stopper.state_dict(),
                       "val_loss": val_loss, "best_val": best_val, "config": asdict(cfg),
                       "val_U_rel": val_u, "val_p_rel": val_p, "val_nut_rel": val_nut,
                       "r2_u": g["u"], "r2_p": g["p"]}
            save_checkpoint(os.path.join(cfg.out_dir, "ay_cfd_latest.pt"), payload)
            if is_best:
                save_checkpoint(os.path.join(cfg.out_dir, "ay_cfd_best.pt"), payload)

        if should_stop:
            _log(f"early stop at epoch {epoch} (no improvement in {args.patience})")
            break

    _log(f"done. best val: {best_val:.4f}")
    cleanup_ddp()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="AY model trainer")
    p.add_argument("--physics", choices=["fea", "cfd"], default="fea")
    # shared
    p.add_argument("--out_dir",       default="./checkpoints")
    p.add_argument("--epochs",        type=int,   default=None)
    p.add_argument("--lr",            type=float, default=None)
    p.add_argument("--weight_decay",  type=float, default=1e-4)
    p.add_argument("--d_model",       type=int,   default=D.D_MODEL)
    p.add_argument("--n_transolver",  type=int,   default=D.N_TRANSOLVER)
    p.add_argument("--n_gnn_fine",    type=int,   default=D.N_GNN_FINE)
    p.add_argument("--n_gnn_coarse",  type=int,   default=D.N_GNN_COARSE)
    p.add_argument("--n_slices",      type=int,   default=D.N_SLICES)
    p.add_argument("--dropout",       type=float, default=0.0)
    p.add_argument("--gumbel_routing", action="store_true",
                   help="Gumbel noise on Transolver slice routing (extension; default off = paper-faithful)")
    p.add_argument("--grad_clip",     type=float, default=1.0)
    p.add_argument("--checkpoint",    default=None)
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--patience",      type=int,   default=0, help="early-stop patience (0=off)")
    p.add_argument("--min_delta",     type=float, default=0.0)
    # FEA
    p.add_argument("--data_dir",      default="./data/processed")
    p.add_argument("--n_train",       type=int,   default=120)
    p.add_argument("--n_val",         type=int,   default=20)
    p.add_argument("--stress_weight", type=float, default=1.0)
    # CFD
    p.add_argument("--data_root",     default="./data/airfrans/Dataset")
    p.add_argument("--n_nodes",       type=int,   default=25000)
    p.add_argument("--accum_steps",   type=int,   default=8)
    p.add_argument("--warmup_epochs", type=int,   default=10)
    p.add_argument("--num_workers",   type=int,   default=4)
    p.add_argument("--cache_dir",     default=None)
    p.add_argument("--pressure_weight", type=float, default=0.5)
    p.add_argument("--nut_weight",      type=float, default=0.3)
    p.add_argument("--coord_scale",     type=float, default=10.0,
                   help="divide raw coords by this before Fourier encoding "
                        "(AirFRANS: 10.0 puts farfield ±50m coords in ±5)")
    p.add_argument("--n_stats",       type=int,   default=64, help="cases for CFD target stats")
    p.add_argument("--max_cases",     type=int,   default=None, help="cap dataset size (debug)")
    p.add_argument("--amp",           action="store_true", help="bf16 mixed precision")
    p.add_argument("--compile",       action="store_true",
                   help="torch.compile(dynamic=True) — best-effort; expect graph "
                        "breaks at scatter ops, measure before keeping")
    p.add_argument("--auto_download", action="store_true",
                   help="fetch the ~9.3 GB AirFRANS dataset if data_root is missing")

    args = p.parse_args()
    set_seed(args.seed, deterministic=args.deterministic)

    if args.physics == "fea":
        cfg = AYConfig(
            data_dir=args.data_dir, out_dir=args.out_dir,
            epochs=args.epochs or 100, lr=args.lr or 1e-3, weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            d_model=args.d_model, n_transolver=args.n_transolver,
            n_gnn_fine=args.n_gnn_fine, n_gnn_coarse=args.n_gnn_coarse,
            n_slices=args.n_slices, dropout=args.dropout,
            gumbel_routing=args.gumbel_routing,
            n_train=args.n_train, n_val=args.n_val, stress_weight=args.stress_weight,
        )
        run_fea(cfg, args)
    else:
        cfg = AYCFDConfig(
            data_root=args.data_root, out_dir=args.out_dir,
            epochs=args.epochs or 500, lr=args.lr or 5e-5, weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            d_model=args.d_model, n_transolver=args.n_transolver,
            n_gnn_fine=args.n_gnn_fine, n_gnn_coarse=args.n_gnn_coarse,
            n_slices=args.n_slices, dropout=args.dropout,
            gumbel_routing=args.gumbel_routing,
            n_nodes=args.n_nodes, accum_steps=args.accum_steps,
            warmup_epochs=args.warmup_epochs, num_workers=args.num_workers,
            cache_dir=args.cache_dir, pressure_weight=args.pressure_weight,
            nut_weight=args.nut_weight, coord_scale=args.coord_scale,
        )
        run_cfd(cfg, args)


if __name__ == "__main__":
    main()
