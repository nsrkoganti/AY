"""
ay/training/utils.py — Training-loop infrastructure.

Reusable, model-agnostic helpers that turn a bare training script into a
reproducible, observable run:

* ``set_seed``        — seed python/numpy/torch (+ optional cuDNN determinism).
* ``EarlyStopper``    — patience-based early stopping on a monitored metric.
* ``RunLogger``       — mirrors progress to stdout and a logfile, and appends a
                        structured metrics row per epoch to ``history.jsonl``.
* ``save_checkpoint`` — atomic torch.save (tmp + rename) so a crash mid-write
                        never corrupts the resume target.
* ``count_parameters``— trainable / total parameter breakdown.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


# ── Backend configuration ───────────────────────────────────────────────────────

def enable_tf32() -> None:
    """Allow TF32 tensor-core math for fp32 matmuls/convs (Ampere+ GPUs).

    bf16 autocast (``--amp``) already covers most training ops; this speeds up
    the remaining fp32 paths — notably the fp32 validation loop — at ~1e-3
    relative precision, well below the surrogate's error floor. Safe to call
    on CPU-only builds (the flags are simply ignored there).
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


# ── Reproducibility ─────────────────────────────────────────────────────────────

def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed all RNGs. ``deterministic=True`` also forces cuDNN deterministic
    kernels (slower, but bit-reproducible on a fixed GPU/driver)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


# ── Early stopping ──────────────────────────────────────────────────────────────

class EarlyStopper:
    """Stop training when the monitored metric stops improving.

    Parameters
    ----------
    patience  : epochs to wait for an improvement before signalling stop.
                ``patience <= 0`` disables early stopping entirely.
    min_delta : minimum decrease that counts as an improvement.
    """

    def __init__(self, patience: int = 0, min_delta: float = 0.0) -> None:
        self.patience  = patience
        self.min_delta = min_delta
        self.best      = float("inf")
        self.n_bad     = 0

    def step(self, value: float) -> bool:
        """Record a new metric value; return True if training should stop."""
        if self.patience <= 0:
            return False
        if value < self.best - self.min_delta:
            self.best  = value
            self.n_bad = 0
        else:
            self.n_bad += 1
        return self.n_bad >= self.patience

    def state_dict(self) -> Dict[str, float]:
        """Checkpointable state, so a resumed run doesn't reset the patience
        counter and train ``patience`` extra epochs past the true plateau."""
        return {"best": self.best, "n_bad": self.n_bad}

    def load_state_dict(self, state: Dict[str, float]) -> None:
        self.best  = float(state.get("best", float("inf")))
        self.n_bad = int(state.get("n_bad", 0))


# ── Run logging ─────────────────────────────────────────────────────────────────

class RunLogger:
    """Console + file logger with a machine-readable metrics history.

    Writes:
      * ``<out_dir>/<tag>.log``        — human-readable, timestamped.
      * ``<out_dir>/<tag>_history.jsonl`` — one JSON object per logged epoch.
    """

    # Table column widths (fixed so rows line up across epochs)
    _COL = {"epoch": 10, "loss": 10, "val_U": 9, "val_p": 9, "val_nut": 9,
            "r2_U": 8, "r2_p": 8, "lr": 10, "eta": 9, "note": 4}

    def __init__(self, out_dir: str | Path, tag: str) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path     = self.out_dir / f"{tag}.log"
        self.history_path = self.out_dir / f"{tag}_history.jsonl"
        self.t0 = time.time()
        self._header_printed = False
        self.info(f"Run '{tag}' started {datetime.now().isoformat(timespec='seconds')}")

    def _ts(self) -> str:
        h, rem = divmod(int(time.time() - self.t0), 3600)
        m, s   = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def info(self, msg: str) -> None:
        line = f"[{self._ts()}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def epoch_header(self) -> None:
        """Print the table header once before the first epoch row."""
        sep  = "─" * 104
        head = (f"  {'Epoch':^10}  {'Train Loss':^10}  {'val U%':^9}  {'val p%':^9}  "
                f"{'val nut%':^9}  {'R² U':^8}  {'R² p':^8}  {'LR':^10}  {'ETA':^9}  {'':^4}")
        self.info(sep)
        self.info(head)
        self.info(sep)
        self._header_printed = True

    def epoch_row(self, epoch: int, total: int, train_loss: float,
                  val_u: float, val_p: float, val_nut: float,
                  r2_u: float, r2_p: float, lr: float,
                  t_start: float, is_best: bool, n_bad: int = 0) -> None:
        """Print one formatted table row for an epoch."""
        if not self._header_printed:
            self.epoch_header()

        elapsed = time.time() - t_start
        pct     = epoch / total
        eta_s   = int(elapsed / pct - elapsed) if pct > 0 else 0
        eh, er  = divmod(eta_s, 3600)
        eta     = f"{eh}h{er//60:02d}m" if eh else f"{er//60}m{er%60:02d}s"

        note = "★" if is_best else ""
        if n_bad:
            note = f"⚠{n_bad}"

        row = (f"  {epoch:>4d}/{total:<5d}  {train_loss:^10.4f}  "
               f"{val_u*100:^8.2f}%  {val_p*100:^8.2f}%  {val_nut*100:^8.2f}%  "
               f"{r2_u:^8.4f}  {r2_p:^8.4f}  {lr:^10.2e}  {eta:^9}  {note:^4}")
        self.info(row)

    def metrics(self, row: Dict[str, Any]) -> None:
        """Append a structured metrics row (numbers/strings) to history.jsonl."""
        clean = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                 for k, v in row.items()}
        with open(self.history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(clean) + "\n")

    def save_config(self, cfg: Any, tag: str) -> None:
        """Dump the run config (a dataclass or dict) to ``<tag>_config.json``."""
        data = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
        data = {k: (str(v) if isinstance(v, Path) else v) for k, v in data.items()}
        with open(self.out_dir / f"{tag}_config.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


# ── Checkpointing ───────────────────────────────────────────────────────────────

def save_checkpoint(path: str | Path, payload: Dict[str, Any]) -> None:
    """Atomic save: write to a temp file then rename, so an interrupted save
    cannot leave a half-written (corrupt) checkpoint behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable": trainable, "total": total}


# ── Distributed training ────────────────────────────────────────────────────────

def setup_ddp() -> tuple:
    """Initialise NCCL process group when launched with ``torchrun``.

    Returns ``(rank, local_rank, world_size, device)``.
    ``world_size == 1`` means single-process: no dist init, all ``dist.*``
    calls must be guarded by ``if world_size > 1``.
    """
    rank       = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        import torch.distributed as dist
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size, device


def cleanup_ddp() -> None:
    """Destroy the NCCL process group if one was initialised."""
    import torch.distributed as dist
    if dist.is_initialized():
        dist.destroy_process_group()
