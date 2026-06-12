"""
tools/symbolic_cl.py — Symbolic regression for a closed-form lift polar.

STANDALONE analysis tool. It does NOT import or run the AY model and changes
nothing in the training pipeline. It fits a symbolic expression

    C_L  ≈  f(Re, AoA, camber, thickness)

to the **ground-truth** AirFRANS lift coefficient — i.e. the surface-pressure
integral of the real OpenFOAM pressure field, the exact quantity evaluate.py
reports as ``cl_gt``. Fitting the *truth* (not AY's prediction) is deliberate:
regressing AY's output would bake the surrogate's error into the "discovered"
physics. If you instead want a fast distillation of a trained AY, swap the
target — but that is a different goal from finding the underlying polar.

Two phases, independently runnable:

  1. COLLECT  — load each case, integrate surface pressure → (params, C_L, C_D),
                write a CSV. Needs only the loader + pyvista (no model, no PySR).
  2. FIT      — fit PySR on the CSV. Needs PySR (which bootstraps a Julia
                runtime on first import — the friction flagged in review).

The CSV is cached, so you pay the slow VTU read once and can re-fit instantly.

Honest caveats baked into the output:
  * C_L truly depends on the airfoil *shape*, not just 4 scalars — two foils
    with equal (camber, thickness) still differ — so any f(4 params) is an
    approximation. A linear-fit R² is printed as a floor: if SR can't beat it
    meaningfully, the extra machinery isn't buying you anything.
  * The integral is pressure-only (friction omitted), matching metrics.py.

Usage
-----
    # collect only (no PySR needed) — writes cl_polar_train.csv
    python tools/symbolic_cl.py --data_root ./data/airfrans/Dataset \
        --split train --cache_dir ./cache --no_sr

    # collect (or reuse CSV) and fit a symbolic C_L(Re, AoA, camber, thickness)
    python tools/symbolic_cl.py --data_root ./data/airfrans/Dataset \
        --cache_dir ./cache --target CL --niterations 200
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# Windows consoles default to cp1252 and crash on UTF-8 output; force UTF-8.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Allow `python tools/symbolic_cl.py` from the repo root (or anywhere).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ay.loaders.airfrans import AirFRANSDataset            # noqa: E402
from ay.training.metrics  import force_coefficients, spearman  # noqa: E402


# Features fed to SR, in CSV/column order. Re and U_inf are collinear
# (Re = U_inf / ν); we fit on Re per the usual polar convention but store both.
FEATURES = ("Re", "AoA_deg", "camber", "thickness")
CSV_COLS = ("case_name", "U_inf", "Re", "AoA_deg", "camber", "thickness", "C_L", "C_D")


# ── Phase 1: collect ground-truth (params, C_L, C_D) ─────────────────────────────

def collect(args) -> list[dict]:
    """Integrate surface pressure per case → one row of flow params + C_L/C_D.

    Surface nodes are force-kept by the loader, so the pressure integral is
    complete (and C_L is exact) regardless of n_nodes — keep n_nodes modest.
    """
    ds = AirFRANSDataset(args.data_root, n_nodes=args.n_nodes, split=args.split,
                         cache=False, cache_dir=args.cache_dir, max_cases=args.max_cases)
    print(f"Collecting C_L over {len(ds)} '{args.split}' cases "
          f"(n_nodes={args.n_nodes}) ...")

    rows, skipped = [], 0
    for i in range(len(ds)):
        try:
            s  = ds[i]
            fp = s["flow_params"]
            cl, cd = force_coefficients(
                s["targets"]["p"], s["surf_normal"], s["surf_weight"],
                float(fp["U_inf"]), float(fp["AoA_deg"]))
            rows.append({
                "case_name": s["case_name"],
                "U_inf":     float(fp["U_inf"]),
                "Re":        float(fp["Re"]),
                "AoA_deg":   float(fp["AoA_deg"]),
                "camber":    float(fp["camber"]),
                "thickness": float(fp["thickness"]),
                "C_L":       float(cl),
                "C_D":       float(cd),
            })
        except Exception as e:                       # corrupt case / mesh mismatch
            skipped += 1
            print(f"  [skip] case {i}: {type(e).__name__}: {str(e)[:80]}")
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(ds)} done")

    if skipped:
        print(f"  ({skipped} case(s) skipped)")
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {path}")


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in CSV_COLS:
            if k != "case_name":
                r[k] = float(r[k])
    print(f"Loaded {len(rows)} rows <- {path}")
    return rows


# ── Phase 2: symbolic regression ─────────────────────────────────────────────────

def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def linear_floor(X: np.ndarray, y: np.ndarray) -> float:
    """Plain least-squares R² — the floor SR must clear to justify itself."""
    A = np.column_stack([X, np.ones(len(X))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return _r2(y, A @ coef)


def fit_sr(rows: list[dict], target: str, args) -> None:
    col = "C_L" if target == "CL" else "C_D"
    X = np.array([[r[f] for f in FEATURES] for r in rows], dtype=np.float64)
    y = np.array([r[col] for r in rows], dtype=np.float64)

    finite = np.isfinite(y) & np.isfinite(X).all(axis=1)
    X, y = X[finite], y[finite]
    print(f"\nTarget {col}:  n={len(y)}  range=[{y.min():.3f}, {y.max():.3f}]  "
          f"mean={y.mean():.3f}")
    floor = linear_floor(X, y)
    print(f"Linear-fit R² floor (4 features): {floor:.4f}  "
          "— SR must beat this to be worth it.")

    try:
        from pysr import PySRRegressor
    except Exception as e:
        print(f"\nPySR not available ({type(e).__name__}: {e}).")
        print("  pip install pysr   # then, once:  python -c \"import pysr; pysr.install()\"")
        print("  PySR bootstraps a Julia runtime on first import (the flagged friction).")
        print(f"  The CSV is already written; fit it later with any regressor on {FEATURES}.")
        return

    model = PySRRegressor(
        niterations=args.niterations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sin", "sqrt", "square"],
        maxsize=args.maxsize,
        model_selection="best",      # accuracy/complexity Pareto knee
        progress=False,
        deterministic=True,
        random_state=0,
        parallelism="serial",        # required for deterministic mode
        procs=0,
        temp_equation_file=True,
    )
    print(f"\nFitting PySR (niterations={args.niterations}, maxsize={args.maxsize}) ...")
    model.fit(X, y, variable_names=list(FEATURES))

    yhat = np.asarray(model.predict(X), dtype=np.float64)
    print("\n" + "=" * 60)
    print(f"  Symbolic {col}  ≈  {model.sympy()}")
    print("=" * 60)
    print(f"  SR R²:        {_r2(y, yhat):.4f}   (linear floor {floor:.4f})")
    print(f"  Spearman ρ:   {spearman(yhat, y):.4f}   "
          "(rank corr. — the ρ_L the leaderboard cares about)")

    eq_path = Path(args.csv).with_name(Path(args.csv).stem + f"_{col}_equations.csv")
    try:
        model.equations_.to_csv(eq_path)
        print(f"  Pareto front -> {eq_path}")
    except Exception:
        pass


# ── CLI ──────────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description="Symbolic C_L/C_D polar from AirFRANS ground truth")
    ap.add_argument("--data_root", default="./data/airfrans/Dataset")
    ap.add_argument("--split",     default="train", choices=["train", "val", "test"])
    ap.add_argument("--n_nodes",   type=int, default=4000,
                    help="surface is force-kept, so C_L is exact even small")
    ap.add_argument("--max_cases", type=int, default=None)
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--csv",       default=None,
                    help="CSV path (default cl_polar_<split>.csv); reused if present")
    ap.add_argument("--recollect", action="store_true",
                    help="re-integrate from VTU even if the CSV exists")
    ap.add_argument("--target",    default="CL", choices=["CL", "CD"])
    ap.add_argument("--no_sr",     action="store_true", help="collect CSV only, skip PySR")
    ap.add_argument("--niterations", type=int, default=200)
    ap.add_argument("--maxsize",     type=int, default=22)
    args = ap.parse_args()

    csv_path = Path(args.csv) if args.csv else Path(f"cl_polar_{args.split}.csv")
    args.csv = str(csv_path)

    if csv_path.exists() and not args.recollect:
        rows = read_csv(csv_path)
    else:
        rows = collect(args)
        if not rows:
            sys.exit("No cases collected — check --data_root / --split.")
        write_csv(rows, csv_path)

    if args.no_sr:
        print("--no_sr set: CSV written, skipping symbolic regression.")
        return
    fit_sr(rows, args.target, args)


if __name__ == "__main__":
    main()
