"""Fixes A4/A7/E1: new 126-day networks with the locked TMFG + 20-seed Leiden code (pipeline_v2.networks), saved under
experiments/fixes_2026-11-24/networks/<variant>/<quarter>.npz. Resumable; workers skip finished units.
  loo        market-residual layer with a leave-one-out equal-weight factor (stock j is regressed on the mean of the other N-1)
  m2to10     correlation of returns rebuilt from principal modes 2..10 only (mode 1 and modes 11+ removed)
  nullKK     shuffled null, draw KK = 01..20 (independent within-column permutations; locked draw is seeded f"{h}-{q}")
  (modes 11+ only = networks_ext/pca10, already built by pipeline_v2.extensions)
Usage: python s9_networks.py <worker> <n_workers> <budget_s> [variants comma list] [horizon]"""
import sys, time, zlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline_v2 import universe as U
from pipeline_v2.networks import window, tmfg_arrays, leiden_runs
NET = Path(__file__).resolve().parent / "networks"
ALL = ["loo", "m2to10"] + [f"null{k:02d}" for k in range(1, 21)]

def loo_residuals(X):
    N = X.shape[1]; Xc = X - X.mean(0); S = Xc.sum(1, keepdims=True); M = (S - Xc) / (N - 1)   # column j = demeaned mean of the others
    beta = (Xc * M).sum(0) / (M * M).sum(0); return Xc - M * beta

def corr_of(v, X, q, h):
    if v == "loo": return np.corrcoef(loo_residuals(X).T)
    if v == "m2to10":
        Z = (X - X.mean(0)) / X.std(0, ddof=1); Uu, S, Vt = np.linalg.svd(Z, full_matrices=False); return np.corrcoef(((Uu[:, 1:10] * S[1:10]) @ Vt[1:10]).T)
    k = int(v[4:]); rng = np.random.default_rng(zlib.crc32(f"nulldraw-{k}-{h}-{q}".encode()))
    return np.corrcoef(np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])]).T)

def path(v, h, q): return NET / (v if h == 126 else f"{v}_{h}") / f"{q}.npz"

if __name__ == "__main__":
    worker, nw, budget = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    vs = sys.argv[4].split(",") if len(sys.argv) > 4 else ALL; h = int(sys.argv[5]) if len(sys.argv) > 5 else 126
    R, _ = U.load(); t0 = time.time(); units = [(v, q, pos) for hh, q, pos in U.units(R.index) if hh == h for v in vs]
    for i, (v, q, pos) in enumerate(units):
        if i % nw != worker or path(v, h, q).exists(): continue
        if time.time() - t0 > budget: break
        w = window(R, pos, h); nodes = list(w.columns); X = w.to_numpy(float); t1 = time.time()
        e, wt, c = tmfg_arrays(corr_of(v, X, q, h), nodes, False); parts, qual = leiden_runs(len(nodes), e, wt)
        p = path(v, h, q); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_name(p.stem + ".tmp.npz")
        np.savez_compressed(tmp, nodes=np.array(nodes), edges=e, w=wt, c=c, parts=parts, q=qual); tmp.rename(p)
        print(v, q, round(time.time() - t1, 1), flush=True)
    left = sum((not path(v, h, q).exists()) for i, (v, q, _) in enumerate(units) if i % nw == worker); print("worker", worker, "remaining", left, flush=True)
