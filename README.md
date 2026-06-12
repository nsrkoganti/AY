# AY — Encoder-Only Physics Surrogate

Standalone project (no DEPTH dependency). A production-grade implementation of the
pure encoder stack —
**Fourier Position Encoding → GNO → Transolver → head** — validated as a
data-driven baseline before any physics components (PRNN, GRU decoder, PINN) are
added on top.

The pipeline is purely data-driven: it learns input→output mappings from
simulation data, the same setting as the original Transolver paper.

## Structure

```
AY/
├── train.py                 # training entry point:  --physics fea | cfd
├── evaluate.py              # benchmark evaluation → rel-L2, R², C_L, rho_L
├── requirements.txt
├── pyproject.toml
├── tests/
│   └── test_smoke.py        # 23 CPU tests (model, metrics, dataset, splits, train loop)
└── ay/
    ├── model/
    │   ├── encoding.py      # Fourier position encoding (fixed random B + linear)
    │   ├── gno.py           # multi-scale Graph Neural Operator
    │   ├── transolver.py    # physics-slice attention blocks
    │   └── ay_model.py      # AYModel = encoder + head ('fea' or 'cfd' mode)
    ├── training/
    │   ├── config.py        # FEA hyperparameters (AYConfig)
    │   ├── cfd_config.py    # AirFRANS hyperparameters (AYCFDConfig)
    │   ├── metrics.py       # rel-L2, streaming R², force coefficients, Spearman
    │   └── utils.py         # seeding, early stopping, run logging, checkpoints
    └── loaders/
        ├── dataset.py       # FEA NPZ case loader (AYDataset)
        └── airfrans.py      # AirFRANS VTU loader (AirFRANSDataset)
```

## Modes

| | `fea` | `cfd` |
|--|--|--|
| Data | NPZ cases (node_features / physics_targets / graph_edges) | AirFRANS 1001 RANS k-ω SST airfoil cases |
| Output | disp [N,3] + stress [N,6] | u [N,3], p [N,1], nut [N,1] |
| Target standardisation | σ-buffers (disp+stress) | per-field mean/std buffers |
| Loss | σ-normalised MSE | rel-L2(u) + 0.5·rel-L2(p) + 0.1·rel-L2(nut) |
| Default LR / epochs | 1e-3 / 100 | 5e-5 / 500 (10-epoch warmup → cosine) |

Both modes standardise their targets via persistent buffers, so the head
predicts ~O(1) values and starts at the training-mean field — the same
output-conditioning that fixed the FEA stress collapse in DEPTH.

Default architecture (both modes): d_model=256, 128 Fourier freqs,
GNO 6 fine + 3 coarse layers (kernel hidden 128), Transolver 8 blocks ×
64 slices × 8 heads.

## Usage

### Train

```bash
# FEA (structural)
python train.py --physics fea --data_dir ./data/processed

# AirFRANS (CFD) — use --cache_dir, first epoch builds graphs from VTU
python train.py --physics cfd --data_root ./data/airfrans/Dataset --cache_dir ./cache

# Smoke test on a handful of cases
python train.py --physics cfd --data_root ./data/airfrans/Dataset --epochs 5 --max_cases 8

# Resume (model + optimizer + scheduler + best-so-far all restored)
python train.py --physics cfd --checkpoint checkpoints/ay_cfd_latest.pt

# Extras: early stopping, bf16 mixed precision, deterministic, torch.compile
python train.py --physics cfd --patience 30 --amp --deterministic
python train.py --physics cfd --amp --compile   # opt-in; measure before keeping
```

### Evaluate

Produces leaderboard-style metrics and writes them to JSON. Comparability
caveats: `CL_MAE` and `rho_L` are directly comparable to the published
AirFRANS table **only when the official split is used** (see Data splits
below); per-field rel-L2 is computed on physical fields, so the paper's
pooled "volume" column (normalised fields) is not a like-for-like row.

```bash
python evaluate.py --physics cfd --checkpoint checkpoints/ay_cfd_best.pt \
    --data_root ./data/airfrans/Dataset --split test --cache_dir ./cache
```

Reported metrics:

| Metric | Meaning |
|--|--|
| `rel_l2_U/p/nut` | per-field relative-L2 error |
| `rel_l2_p_surface` | pressure error on airfoil-surface nodes only |
| `r2_U/p/nut` | coefficient of determination per field |
| `CL_MAE` | mean-abs lift-coefficient error (surface pressure integral) |
| `rho_L` | Spearman rank correlation of predicted vs true C_L |

`CL_MAE` and `rho_L` are the rows directly comparable to the Transolver paper's
AirFRANS table (the evaluator prints that reference table for context).

### Data splits (AirFRANS)

If `Dataset/manifest.json` is present (it ships inside the official
Dataset.zip), AY uses the **official 'full' task split**: test = the official
200-case `full_test` list; val = a seeded 10% carve-out of the 800-case
`full_train` list; train = the remaining 720. Without a manifest it falls
back to a seeded-shuffle 80/10/10 (never a sorted slice — case names start
with U∞, so lexicographic slicing skews flow conditions across splits).

### Test

```bash
pip install -r requirements.txt
pytest -q                 # or: python tests/test_smoke.py
```

## Artifacts per run (in `--out_dir`)

```
ay_{fea,cfd}_best.pt        # lowest val loss (carries config + best_val + R²)
ay_{fea,cfd}_latest.pt      # auto-resume target
ay_{fea,cfd}_config.json    # exact hyperparameters used
ay_{fea,cfd}_history.jsonl  # one metrics row per epoch (train/val/R²/lr)
ay_{fea,cfd}.log            # timestamped console log
cfd_field_stats_*.pt        # cached CFD target mean/std, fingerprinted by dataset slice
```

## Robustness features

- **Paper-faithful routing by default**: Transolver slice routing is plain
  softmax (as published); `--gumbel_routing` enables the experimental
  Gumbel-noise variant.
- **Surface mask by geometry**: airfoil-surface nodes are identified by exact
  KD-tree coordinate matching against the volume mesh (hard error on
  mismatch), not by optional VTK ID arrays that can silently be absent.
- **GPU throughput**: TF32 enabled automatically on CUDA; pinned-memory loaders
  with async H2D copies; coarse-graph size passed from the loader (no per-step
  device sync); `--compile` for opt-in `torch.compile(dynamic=True)`.
- **Reproducible**: `--seed` (+ `--deterministic` for cuDNN); config dumped per run.
- **Early stopping**: `--patience` / `--min_delta` on the monitored val loss.
- **Non-finite guard**: NaN/Inf losses are skipped (and counted), never silently
  corrupting the optimiser.
- **Atomic checkpoints**: write-to-temp + rename, so an interrupted save can't
  corrupt the resume target.
- **Streaming R²**: exact one-pass over a whole split, no full-prediction buffer.

## Roadmap

1. ✅ Encoder-only baseline (this repo)
2. ✅ Benchmark evaluation comparable to AirFRANS leaderboard (`evaluate.py`)
3. ⬜ Verify convergence on AirFRANS (target: val_U% steadily dropping, no NaNs)
4. ⬜ Add PRNN (Chaboche plasticity) for nonlinear FEA
5. ⬜ Add PINN residual losses
6. ⬜ Uncertainty quantification (conformal / MC-Dropout via `--dropout 0.1`)
