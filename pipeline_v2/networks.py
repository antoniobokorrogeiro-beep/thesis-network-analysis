"""Stage A: per (horizon, quarter) build Pearson / market-residual / Ledoit-Wolf-partial / shuffled-null TMFGs,
run N_SEEDS Leiden partitions on each, and checkpoint to npz. Resumable: finished units are skipped.
Usage: python -m pipeline_v2.networks <worker> <n_workers> [budget_seconds]"""
import sys, time, zlib, numpy as np, pandas as pd, igraph as ig, leidenalg
from sklearn.covariance import LedoitWolf
from . import config as C, universe as U
sys.path.insert(0, str(C.ROOT))
from temporal_sp500_tmfg import build_tmfg_from_correlation, correlation_to_distance   # validated TMFG builder (legacy module)

def window(R, pos, h):
    """Complete-case window: a node enters only if it has a return on every day of the window. No imputation."""
    w = R.iloc[pos - h:pos]; w = w.loc[:, w.notna().all()]
    return w.loc[:, w.var() > 1e-12]

def market_residuals(X):
    m = X.mean(axis=1); mc = m - m.mean(); Xc = X - X.mean(axis=0)
    beta = Xc.T @ mc / (mc @ mc)
    return Xc - np.outer(mc, beta)

def lw_partial(X):
    lw = LedoitWolf().fit(X); P = np.linalg.inv(lw.covariance_); d = np.sqrt(np.diag(P))
    pc = -P / np.outer(d, d); np.fill_diagonal(pc, 1.0)
    return np.clip(pc, -1, 1), float(lw.shrinkage_)

def tmfg_arrays(corr, nodes, absolute=False):
    df = pd.DataFrame(corr, index=nodes, columns=nodes)
    if absolute:
        dep = df.abs(); g = build_tmfg_from_correlation(df.copy(), distance=correlation_to_distance(dep.copy()), similarity=dep.copy())
    else:
        g = build_tmfg_from_correlation(df.copy())
    ix = {n: i for i, n in enumerate(nodes)}
    e = np.array([(ix[u], ix[v]) for u, v in g.edges()], dtype=np.int32)
    w = np.array([g[u][v]["similarity"] for u, v in g.edges()], dtype=np.float32)
    c = np.array([g[u][v]["correlation"] for u, v in g.edges()], dtype=np.float32)
    return e, w, c

def leiden_runs(n, e, w):
    G = ig.Graph(n=n, edges=e.tolist()); parts = np.empty((C.N_SEEDS, n), dtype=np.int16); q = np.empty(C.N_SEEDS)
    for s in range(C.N_SEEDS):
        p = leidenalg.find_partition(G, leidenalg.ModularityVertexPartition, weights=w.tolist(), seed=s)
        parts[s] = p.membership; q[s] = p.quality()
    return parts, q

def build_unit(R, h, quarter, pos):
    w = window(R, pos, h); nodes = list(w.columns); X = w.to_numpy(float); N = len(nodes)
    out = dict(nodes=np.array(nodes), n_nodes=N, start=str(w.index[0].date()), end=str(w.index[-1].date()))
    Cp = np.corrcoef(X.T); iu = np.triu_indices(N, 1)
    out["mean_rho_pearson"] = float(Cp[iu].mean()); out["lam1_share"] = float(np.linalg.eigvalsh(Cp)[-1] / N)
    Cr = np.corrcoef(market_residuals(X).T); out["mean_rho_resid"] = float(Cr[iu].mean())
    Pc, shrink = lw_partial(X); out["lw_shrinkage"] = shrink; out["mean_abs_partial"] = float(np.abs(Pc[iu]).mean())
    rng = np.random.default_rng(zlib.crc32(f"{h}-{quarter}".encode()))
    Cs = np.corrcoef(np.column_stack([rng.permutation(X[:, j]) for j in range(N)]).T)
    for layer, corr, ab in (("pearson", Cp, False), ("resid", Cr, False), ("partial", Pc, True), ("null", Cs, False)):
        e, wt, c = tmfg_arrays(corr, nodes, ab); parts, q = leiden_runs(N, e, wt)
        out.update({f"{layer}_edges": e, f"{layer}_w": wt, f"{layer}_c": c, f"{layer}_parts": parts, f"{layer}_q": q})
    return out

def path(h, quarter):
    return C.NET / str(h) / f"{quarter}.npz"

def main():
    worker, n_workers = int(sys.argv[1]), int(sys.argv[2]); budget = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
    R, _ = U.load(); t0 = time.time(); mine = [u for i, u in enumerate(U.units(R.index)) if i % n_workers == worker]
    def stale(h, quarter, pos):
        """A checkpoint is reused only if it was built on exactly the current window universe."""
        p = path(h, quarter)
        return (not p.exists()) or list(np.load(p)["nodes"]) != list(window(R, pos, h).columns)
    for h, quarter, pos in mine:
        if time.time() - t0 > budget: break
        if not stale(h, quarter, pos): continue
        if path(h, quarter).exists():
            old = C.V2 / "_superseded" / "networks" / str(h); old.mkdir(parents=True, exist_ok=True); path(h, quarter).rename(old / f"{quarter}_{int(time.time())}.npz")
        t1 = time.time(); out = build_unit(R, h, quarter, pos); p = path(h, quarter); p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz"); np.savez_compressed(tmp, **out); tmp.rename(p)
        print(h, quarter, out["n_nodes"], round(time.time() - t1, 1), flush=True)
    print("worker", worker, "remaining", sum(stale(*u) for u in mine), flush=True)

if __name__ == "__main__":
    main()
