"""
tests/test_smoke.py — Fast CPU smoke + correctness tests for AY.

Runs under pytest:   pytest -q
or as a plain script: python tests/test_smoke.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

# allow running as a bare script from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ay.model import AYModel
from ay.training.metrics import rel_l2, R2Accumulator, force_coefficients, spearman
from ay.training.utils import EarlyStopper, set_seed, save_checkpoint
from ay.loaders.dataset import _build_coarse_graph, AYDataset, fea_targets


# ── helpers ─────────────────────────────────────────────────────────────────────

def _toy_graph(n=200, nc=24, e=900, ec=80, seed=0):
    g = torch.Generator().manual_seed(seed)
    coords = torch.rand(n, 3, generator=g)
    nf = torch.rand(n, 21, generator=g); nf[:, :3] = coords
    ei = torch.randint(0, n, (e, 2), generator=g)
    ea = torch.rand(e, 7, generator=g)
    n2c = torch.randint(0, nc, (n,), generator=g)
    cei = torch.randint(0, nc, (ec, 2), generator=g)
    cea = torch.rand(ec, 7, generator=g)
    return coords, nf, ei, ea, cei, cea, n2c


def _tiny_model(mode):
    return AYModel(mode=mode, d_model=32, n_freqs=8, n_gnn_fine=2, n_gnn_coarse=1,
                   gno_kernel_hidden=32, n_slices=8, n_heads=4, n_transolver=2)


# ── tests ───────────────────────────────────────────────────────────────────────

def test_forward_backward_both_modes():
    coords, nf, ei, ea, cei, cea, n2c = _toy_graph()
    for mode in ("fea", "cfd"):
        m = _tiny_model(mode)
        out = m(coords, nf, ei, ea, cei, cea, n2c)
        if mode == "fea":
            assert out.shape == (200, 9)
            loss = out.pow(2).mean()
        else:
            assert out["u"].shape == (200, 3)
            assert out["p"].shape == (200, 1)
            assert out["nut"].shape == (200, 1)
            loss = sum(v.pow(2).mean() for v in out.values())
        loss.backward()
        assert torch.isfinite(loss)
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)


def test_cfd_target_norm_predicts_mean_at_init():
    """With a near-zero-init head, denormalised output ≈ the set mean field."""
    coords, nf, ei, ea, cei, cea, n2c = _toy_graph()
    m = _tiny_model("cfd")
    mean = {"u": torch.tensor([10., 2., 0.]), "p": torch.tensor([500.]), "nut": torch.tensor([1e-3])}
    std  = {"u": torch.tensor([5., 5., 1.]),  "p": torch.tensor([300.]), "nut": torch.tensor([2e-3])}
    m.set_cfd_norm({k: (mean[k], std[k]) for k in mean})
    m.eval()
    with torch.no_grad():
        out = m(coords, nf, ei, ea, cei, cea, n2c)
    # head[-1] init std=0.01 → output is small * std + mean, so close to mean
    assert abs(out["p"].mean().item() - 500.0) < 150.0
    assert out["u"].mean(0)[0].item() > 3.0   # pulled toward 10, not ~0


def test_r2_accumulator():
    g = torch.randn(500, 5)
    perfect = R2Accumulator(); perfect.update(g.clone(), g)
    r2 = perfect.grouped({"a": slice(0, 3), "b": slice(3, 5)})
    assert abs(r2["a"] - 1.0) < 1e-6 and abs(r2["b"] - 1.0) < 1e-6
    # predicting the mean → R² = 0
    meanpred = g.mean(0, keepdim=True).expand_as(g).clone()
    zero = R2Accumulator(); zero.update(meanpred, g)
    z = zero.grouped({"a": slice(0, 5)})
    assert abs(z["a"]) < 1e-4


def test_rel_l2_scale_invariance():
    a, b = torch.randn(100, 3), torch.randn(100, 3)
    base = rel_l2(a, b)
    for c in (0.01, 7.5, 1000.0):
        assert abs(rel_l2(a * c, b * c) - base) < 1e-5


def test_force_coefficients_analytic():
    p = torch.tensor([[-2.0]])                 # kinematic pressure
    n = torch.tensor([[0.0, 1.0, 0.0]])        # outward normal +y
    w = torch.tensor([1.0])                    # arc length
    cl, cd = force_coefficients(p, n, w, u_inf=1.0, aoa_deg=0.0)
    # F = -(p*w)*n = (0,2,0); L = fy = 2; q = 0.5 → C_L = 4
    assert abs(cl - 4.0) < 1e-6 and abs(cd - 0.0) < 1e-6


def test_spearman_monotonic():
    a = np.array([1., 2., 3., 4., 5.])
    assert abs(spearman(a, a * 3 + 1) - 1.0) < 1e-9
    assert abs(spearman(a, -a) + 1.0) < 1e-9


def test_coarse_graph_is_spatial():
    g = torch.Generator().manual_seed(1)
    coords = torch.rand(150, 3, generator=g)
    cei, cea, n2c = _build_coarse_graph(coords, n_coarse=12)
    # reproduce the supernode choice and assert nearest-assignment
    c = coords.numpy(); N = 150; Nc = 12
    stride = max(N // Nc, 1)
    cidx = np.arange(0, N, stride)[:Nc]
    super_xyz = c[cidx]
    d = np.linalg.norm(c[:, None, :] - super_xyz[None], axis=-1)   # [N, Nc]
    expected = d.argmin(1)
    assert np.array_equal(n2c.numpy(), expected)
    assert cea.shape[1] == 7 and cei.shape[1] == 2


def test_early_stopper():
    s = EarlyStopper(patience=3, min_delta=0.0)
    assert not s.step(1.0)
    assert not s.step(0.9)        # improve
    assert not s.step(0.95)       # bad 1
    assert not s.step(0.95)       # bad 2
    assert s.step(0.95)           # bad 3 → stop
    assert EarlyStopper(patience=0).step(1.0) is False   # disabled


def test_checkpoint_roundtrip_with_cfd_buffers():
    m1 = _tiny_model("cfd")
    m1.set_cfd_norm({"u": (torch.tensor([1., 2., 3.]), torch.tensor([1., 1., 1.])),
                     "p": (torch.tensor([9.]), torch.tensor([2.])),
                     "nut": (torch.tensor([0.5]), torch.tensor([0.1]))})
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ck.pt"
        save_checkpoint(path, {"model_state": m1.state_dict()})
        m2 = _tiny_model("cfd")
        m2.load_state_dict(torch.load(path, weights_only=False)["model_state"])
    assert torch.allclose(m2.cfd_p_mean, torch.tensor([9.0]))
    assert torch.allclose(m2.cfd_u_mean, torch.tensor([1., 2., 3.]))


def test_dataset_npz_and_one_train_step(tmp_path_factory=None):
    """Synthetic NPZ case → AYDataset → one FEA optimiser step."""
    d = Path(tempfile.mkdtemp())
    case = d / "case_0000"; case.mkdir(parents=True)
    N = 120
    rng = np.random.default_rng(0)
    coords = rng.random((N, 3)).astype(np.float32)
    nf = rng.random((N, 21)).astype(np.float32); nf[:, :3] = coords
    np.savez(case / "node_features.npz", node_features=nf)
    np.savez(case / "physics_targets.npz", targets=rng.random((N, 29)).astype(np.float32))
    E = 400
    ei = rng.integers(0, N, (2, E)).astype(np.int64)
    ea = rng.random((E, 7)).astype(np.float32)
    np.savez(case / "graph_edges.npz", edge_index=ei, edge_attr=ea)

    ds = AYDataset(data_dir=str(d), n_coarse=16)
    s = ds[0]
    assert s["node_features"].shape == (N, 21)
    assert s["edge_index"].shape[1] == 2          # normalised to [E,2]
    assert s["coarse_edge_index"].shape[1] == 2

    m = _tiny_model("fea")
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    coords = s["node_features"][:, :3]
    out = m(coords, s["node_features"], s["edge_index"], s["edge_attr"],
            s["coarse_edge_index"], s["coarse_edge_attr"], s["node_to_coarse"])
    gt = fea_targets(s["targets"])
    loss = ((out - gt) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    assert torch.isfinite(loss)


def test_cfd_training_integration():
    """Full run_cfd path on a fake AirFRANS-shaped dataset (no download)."""
    import argparse
    import torch.utils.data as tud
    import train as train_mod

    class FakeAirfrans(tud.Dataset):
        def __init__(self, data_root, n_nodes, split, cache, cache_dir,
                     max_cases, auto_download=False):
            self.n = 6 if split == "train" else 3
        def __len__(self): return self.n
        def __getitem__(self, i):
            gen = torch.Generator().manual_seed(i + 1)
            N = 120
            coords = torch.rand(N, 3, generator=gen)
            nf = torch.rand(N, 21, generator=gen); nf[:, :3] = coords
            ei = torch.randint(0, N, (300, 2), generator=gen)
            ea = torch.rand(300, 7, generator=gen)
            Nc = 16
            n2c = torch.randint(0, Nc, (N,), generator=gen)
            cei = torch.randint(0, Nc, (40, 2), generator=gen)
            cea = torch.rand(40, 7, generator=gen)
            # physical-scale targets (pressure ~1e3) to exercise standardisation
            U = coords @ torch.tensor([[30., 0., 0.], [0., 30., 0.], [0., 0., 1.]]) + 5.0
            p = (coords[:, :1] * 2000.0 - 500.0)
            nut = coords[:, :1] * 1e-3
            w = torch.zeros(N); w[:10] = 0.1
            nrm = torch.zeros(N, 3); nrm[:10, 1] = 1.0
            return {"coords": coords, "node_features": nf,
                    "edge_index": ei, "edge_attr": ea,
                    "coarse_edge_index": cei, "coarse_edge_attr": cea,
                    "node_to_coarse": n2c,
                    "targets": {"U": U, "p": p, "nut": nut},
                    "surf_normal": nrm, "surf_weight": w,
                    "flow_params": {"U_inf": torch.tensor(30.0), "AoA_deg": torch.tensor(5.0)},
                    "case_name": f"fake_{i}"}

    orig = train_mod.AirFRANSDataset
    train_mod.AirFRANSDataset = FakeAirfrans
    try:
        d = Path(tempfile.mkdtemp())
        from ay.training import AYCFDConfig
        cfg = AYCFDConfig(out_dir=str(d), epochs=2, d_model=32, n_freqs=8,
                          n_gnn_fine=2, n_gnn_coarse=1, gno_kernel_hidden=32,
                          n_slices=8, n_heads=4, n_transolver=2,
                          accum_steps=4, warmup_epochs=1, num_workers=0)
        args = argparse.Namespace(checkpoint=None, patience=0, min_delta=0.0,
                                  amp=False, max_cases=None, n_stats=4)
        train_mod.run_cfd(cfg, args)
        ck = torch.load(d / "ay_cfd_best.pt", weights_only=False)
        assert ck["mode"] == "cfd"
        assert "config" in ck and "best_val" in ck and "r2_u" in ck and "val_nut_rel" in ck
        expected = ck["val_U_rel"] + cfg.pressure_weight * ck["val_p_rel"] + cfg.nut_weight * ck["val_nut_rel"]
        assert abs(ck["val_loss"] - expected) < 1e-8
        # target standardisation buffers were set from the data (pressure mean ~ -500..1500)
        stats_path = train_mod.cfd_stats_cache_path(
            d, FakeAirfrans("ignored", cfg.n_nodes, "train", False, None, args.max_cases), args.n_stats, args.max_cases
        )
        assert stats_path.exists()
    finally:
        train_mod.AirFRANSDataset = orig


def test_cfd_stats_cache_path_changes_with_dataset_slice():
    import train as train_mod

    class FakeDataset:
        def __init__(self, data_root, n_nodes, split, cases):
            self.data_root = Path(data_root)
            self.n_nodes = n_nodes
            self.split = split
            self.cases = cases
        def __len__(self):
            return len(self.cases)

    d = Path(tempfile.mkdtemp())
    ds1 = FakeDataset(d / "root_a", 128, "train", [Path("case_1"), Path("case_2")])
    ds2 = FakeDataset(d / "root_a", 256, "train", [Path("case_1"), Path("case_2")])
    p1 = train_mod.cfd_stats_cache_path(d, ds1, n_cases=4, max_cases=None)
    p2 = train_mod.cfd_stats_cache_path(d, ds2, n_cases=4, max_cases=None)
    assert p1 != p2


def test_subsample_mesh_exact_count():
    from ay.loaders.airfrans import _subsample_mesh
    N = 1000
    coords = np.random.randn(N, 3)
    fields = {"implicit_distance": -np.random.rand(N)}
    force_keep = np.zeros(N, dtype=bool)
    force_keep[:100] = True

    c_s, f_s, idx = _subsample_mesh(coords, fields, n_target=400, strategy='surface_weighted', force_keep=force_keep)
    assert len(idx) == 400
    assert np.all(idx[:100] == np.arange(100))


def test_node_features_le_te_from_surface():
    """LE/TE distance features must reference the airfoil surface, not the
    farfield domain corners (regression for the bbox-extremes bug)."""
    from ay.loaders.airfrans import _build_node_features

    rng = np.random.default_rng(0)
    # airfoil surface: 40 nodes along x in [0, 1], |y| small
    n_surf = 40
    sx = np.linspace(0.0, 1.0, n_surf)
    surf = np.stack([sx, 0.05 * np.sin(np.pi * sx), np.zeros(n_surf)], axis=1)
    # farfield: 200 nodes out to ±100 m
    far = np.concatenate([rng.uniform(-100, 100, (200, 2)), np.zeros((200, 1))], axis=1)
    coords = np.concatenate([surf, far]).astype(np.float64)
    surface_mask = np.zeros(len(coords), dtype=bool)
    surface_mask[:n_surf] = True
    impl_dist = -np.abs(coords[:, 1])          # fake negative wall distance
    impl_dist[:n_surf] = 0.0
    flow = {"Re": 2e6, "AoA_deg": 5.0, "U_inf": 30.0}

    nf = _build_node_features(coords, impl_dist, flow, surface_mask)
    assert nf.shape == (len(coords), 21)
    # LE node (x=0 on surface): distance-to-LE ≈ 0; TE node likewise
    assert nf[0, 14] < 1e-6,  "LE feature must be ~0 at the leading edge"
    assert nf[n_surf - 1, 15] < 1e-6, "TE feature must be ~0 at the trailing edge"
    # farfield nodes far from the airfoil: saturated at 1 (5-chord clip)
    far_node = n_surf + int(np.argmax(np.abs(far[:, 0])))
    assert nf[far_node, 14] == 1.0 and nf[far_node, 15] == 1.0
    # sdf_norm clipped to [0,1]
    assert nf[:, 7].min() >= 0.0 and nf[:, 7].max() <= 1.0


def test_split_cases_manifest_and_fallback():
    """split_cases honours the official manifest; without one it shuffles
    (regression for the lexicographic-slice distribution skew)."""
    from ay.loaders.airfrans import AirFRANSDataset
    import json as _json

    # ── manifest path ───────────────────────────────────────────────
    root = Path(tempfile.mkdtemp())
    names = [f"airFoil2D_SST_{u}.0_0.0_1.1_2.2" for u in range(20)]
    for n in names:
        (root / n).mkdir()
    manifest = {"full_train": names[:16], "full_test": names[16:]}
    (root / "manifest.json").write_text(_json.dumps(manifest))

    tr  = AirFRANSDataset.split_cases(root, "train")
    va  = AirFRANSDataset.split_cases(root, "val")
    te  = AirFRANSDataset.split_cases(root, "test")
    assert [p.name for p in te] == names[16:], "test must be exactly full_test"
    assert set(p.name for p in tr) | set(p.name for p in va) == set(names[:16])
    assert not (set(tr) & set(va)), "train/val must be disjoint"
    assert va == AirFRANSDataset.split_cases(root, "val"), "split must be deterministic"

    # ── fallback path (no manifest): shuffled, disjoint, exhaustive ─
    root2 = Path(tempfile.mkdtemp())
    for n in names:
        (root2 / n).mkdir()
    tr2 = AirFRANSDataset.split_cases(root2, "train")
    va2 = AirFRANSDataset.split_cases(root2, "val")
    te2 = AirFRANSDataset.split_cases(root2, "test")
    assert len(tr2) == 16 and len(va2) == 2 and len(te2) == 2
    all_split = set(tr2) | set(va2) | set(te2)
    assert len(all_split) == 20, "splits must partition all cases"
    # shuffled: train must NOT be the first 16 in sorted order
    assert [p.name for p in tr2] != sorted(names)[:16]


def test_gumbel_routing_flag():
    """Default (off): train-mode forward == eval-mode forward (paper-faithful
    deterministic routing). On: train-mode routing is stochastic."""
    coords, nf, ei, ea, cei, cea, n2c = _toy_graph()

    m = _tiny_model("fea")          # gumbel_routing defaults to False
    m.train()
    with torch.no_grad():
        out_train = m(coords, nf, ei, ea, cei, cea, n2c)
    m.eval()
    with torch.no_grad():
        out_eval = m(coords, nf, ei, ea, cei, cea, n2c)
    assert torch.allclose(out_train, out_eval, atol=1e-6), \
        "with gumbel off and dropout 0, train and eval forwards must match"

    mg = AYModel(mode="fea", d_model=32, n_freqs=8, n_gnn_fine=1, n_gnn_coarse=1,
                 gno_kernel_hidden=32, n_slices=8, n_heads=4, n_transolver=1,
                 gumbel_routing=True)
    mg.train()
    with torch.no_grad():
        a = mg(coords, nf, ei, ea, cei, cea, n2c)
        b = mg(coords, nf, ei, ea, cei, cea, n2c)
    assert not torch.allclose(a, b), "gumbel on: train-mode routing must be stochastic"


def test_average_ranks_handles_ties():
    """Spearman fallback ranks must average ties (scipy.rankdata convention)."""
    from ay.training.metrics import _average_ranks
    x = np.array([3.0, 1.0, 3.0, 2.0, 3.0])
    # sorted: 1(pos0), 2(pos1), 3,3,3(pos 2,3,4 → avg 3.0)
    expected = np.array([3.0, 0.0, 3.0, 1.0, 3.0])
    assert np.allclose(_average_ranks(x), expected)
    try:
        from scipy.stats import rankdata
        assert np.allclose(_average_ranks(x), rankdata(x) - 1.0)
    except ImportError:
        pass
    # no ties → plain 0-based ranks
    y = np.array([10.0, -5.0, 3.0])
    assert np.allclose(_average_ranks(y), [2.0, 0.0, 1.0])


def test_subsample_surface_only_warns():
    """force_keep >= n_target returns surface-only sample WITH a warning."""
    import warnings as _w
    from ay.loaders.airfrans import _subsample_mesh
    N = 100
    coords = np.random.randn(N, 3)
    fields = {"implicit_distance": -np.random.rand(N)}
    fk = np.zeros(N, dtype=bool); fk[:60] = True
    with _w.catch_warnings(record=True) as rec:
        _w.simplefilter("always")
        _, _, idx = _subsample_mesh(coords, fields, n_target=50,
                                    strategy='surface_weighted', force_keep=fk)
    assert len(idx) == 60 and np.all(idx == np.arange(60))
    assert any("force_keep" in str(r.message) for r in rec), "must warn loudly"


def test_gno_warns_on_out_of_range_edges():
    import warnings as _w
    from ay.model.gno import GNOLayer
    layer = GNOLayer(d_model=8, d_edge=7, kernel_hidden=8)
    x  = torch.randn(10, 8)
    ei = torch.tensor([[0, 1], [2, 99]])       # second edge out of range
    ea = torch.randn(2, 7)
    with _w.catch_warnings(record=True) as rec:
        _w.simplefilter("always")
        out = layer(x, ei, ea)
    assert out.shape == (10, 8)
    assert any("out-of-range" in str(r.message) for r in rec)


def test_explicit_n_coarse_matches_default():
    """Passing n_coarse from the loader (no GPU sync) must be numerically
    identical to the in-model .max().item() fallback."""
    coords, nf, ei, ea, cei, cea, n2c = _toy_graph()
    m = _tiny_model("fea")
    m.eval()
    nc = int(n2c.max()) + 1
    with torch.no_grad():
        out_default  = m(coords, nf, ei, ea, cei, cea, n2c)
        out_explicit = m(coords, nf, ei, ea, cei, cea, n2c, n_coarse=nc)
    assert torch.equal(out_default, out_explicit)


def test_enable_tf32_safe_on_cpu():
    from ay.training.utils import enable_tf32
    prev = torch.get_float32_matmul_precision()
    try:
        enable_tf32()
        assert torch.get_float32_matmul_precision() == "high"
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.set_float32_matmul_precision(prev)


def test_fea_output_stats_single_case():
    """A 1-case dataset must produce finite mean/std (regression: unbiased std
    divides by N-1=0 → NaN → corrupts model buffers)."""
    import train as train_mod

    d = Path(tempfile.mkdtemp())
    case = d / "case_0000"; case.mkdir(parents=True)
    N = 50
    rng = np.random.default_rng(7)
    nf = rng.random((N, 21)).astype(np.float32)
    np.savez(case / "node_features.npz", node_features=nf)
    np.savez(case / "physics_targets.npz", targets=rng.random((N, 29)).astype(np.float32))
    E = 200
    ei = rng.integers(0, N, (2, E)).astype(np.int64)
    ea = rng.random((E, 7)).astype(np.float32)
    np.savez(case / "graph_edges.npz", edge_index=ei, edge_attr=ea)

    from ay.loaders import AYDataset
    ds = AYDataset(data_dir=str(d))
    device = torch.device("cpu")
    mean, std = train_mod.fea_output_stats(ds, n_train=1, device=device)
    assert torch.isfinite(mean).all(), "mean must be finite for 1-case dataset"
    assert torch.isfinite(std).all(), "std must be finite for 1-case dataset"


def test_empty_fea_val_split_raises():
    """run_fea must refuse to train when the validation split is empty,
    rather than silently selecting best-checkpoint at val_loss=0.0."""
    import argparse
    import train as train_mod
    from ay.training import AYConfig

    d = Path(tempfile.mkdtemp())
    case = d / "data" / "case_0000"; case.mkdir(parents=True)
    N = 50
    rng = np.random.default_rng(8)
    nf = rng.random((N, 21)).astype(np.float32)
    np.savez(case / "node_features.npz", node_features=nf)
    np.savez(case / "physics_targets.npz", targets=rng.random((N, 29)).astype(np.float32))
    E = 200
    ei = rng.integers(0, N, (2, E)).astype(np.int64)
    ea = rng.random((E, 7)).astype(np.float32)
    np.savez(case / "graph_edges.npz", edge_index=ei, edge_attr=ea)

    out = d / "ckpt"
    cfg = AYConfig(data_dir=str(d / "data"), out_dir=str(out),
                   epochs=1, n_train=10, n_val=10,  # 1 case → val empty
                   d_model=32, n_freqs=8, n_gnn_fine=1, n_gnn_coarse=1,
                   gno_kernel_hidden=32, n_slices=8, n_heads=4, n_transolver=1)
    args = argparse.Namespace(checkpoint=None, patience=0, min_delta=0.0, compile=False)
    try:
        train_mod.run_fea(cfg, args)
        assert False, "expected RuntimeError for empty val split"
    except RuntimeError as e:
        assert "empty" in str(e).lower()


# ── script runner ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    set_seed(0)
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            import traceback
            print(f"  FAIL  {fn.__name__}: {e}")
            traceback.print_exc()
    print(f"\n{passed}/{len(fns)} tests passed")
    sys.exit(0 if passed == len(fns) else 1)
