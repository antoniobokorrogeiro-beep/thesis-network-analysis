"""Stage E: extra constructions on the 126-day Pearson window, to test the two design claims.
Filters:  mst (minimum spanning tree), thr (strongest 3N-6 pairs), [TMFG is the locked pearson layer], hc (no graph: average-linkage clustering).
Modes:    pcaK = remove the K largest principal modes of standardised returns before correlating (K = 1, 2, 3, 5, 10), then TMFG.
Null:     sim1f = returns simulated from each stock's own market beta and residual variance (market factor only), then TMFG.
Usage: python -m pipeline_v2.extensions run <worker> <n_workers> [budget_s] | summary"""
import sys, time, zlib, numpy as np, pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_mutual_info_score as AMI
from . import config as C, universe as U
from .networks import window, tmfg_arrays, leiden_runs
from .metrics import load_unit

EXT = C.V2 / "networks_ext"; VARIANTS = ("mst", "thr", "pca1", "pca2", "pca3", "pca5", "pca10", "sim1f"); H = C.CANONICAL

def remove_modes(X, k):
    Z = (X - X.mean(0)) / X.std(0, ddof=1); Uu, S, Vt = np.linalg.svd(Z, full_matrices=False); return Z - (Uu[:, :k] * S[:k]) @ Vt[:k]

def build(variant, X, nodes, q):
    N = len(nodes)
    if variant in ("mst", "thr"):
        Cp = np.corrcoef(X.T); S = 1 - np.sqrt(2 * (1 - np.clip(Cp, -1, 1))) / 2
        if variant == "mst":
            D = np.sqrt(2 * (1 - np.clip(Cp, -1, 1))); np.fill_diagonal(D, 0); t = minimum_spanning_tree(D).tocoo(); e = np.column_stack([t.row, t.col]).astype(np.int32)
        else:
            iu = np.triu_indices(N, 1); o = np.argsort(S[iu])[::-1][:3 * N - 6]; e = np.column_stack([iu[0][o], iu[1][o]]).astype(np.int32)
        return e, S[e[:, 0], e[:, 1]].astype(np.float32)
    if variant.startswith("pca"): corr = np.corrcoef(remove_modes(X, int(variant[3:])).T)
    else:
        rng = np.random.default_rng(zlib.crc32(f"sim1f-{q}".encode())); m = X.mean(1); mc = m - m.mean(); Xc = X - X.mean(0); b = Xc.T @ mc / (mc @ mc); s = (Xc - np.outer(mc, b)).std(0, ddof=1)
        corr = np.corrcoef((np.outer(mc, b) + rng.standard_normal(X.shape) * s).T)
    e, w, _ = tmfg_arrays(corr, nodes, False); return e, w

def path(v, q): return EXT / v / f"{q}.npz"

def run(worker, n_workers, budget):
    R, _ = U.load(); t0 = time.time(); units = [(v, q, pos) for h, q, pos in U.units(R.index) if h == H for v in VARIANTS]
    for i, (v, q, pos) in enumerate(units):
        if i % n_workers != worker or path(v, q).exists(): continue
        if time.time() - t0 > budget: break
        w = window(R, pos, H); nodes = list(w.columns); t1 = time.time(); e, wt = build(v, w.to_numpy(float), nodes, q); parts, qual = leiden_runs(len(nodes), e, wt)
        p = path(v, q); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz"); np.savez_compressed(tmp, nodes=np.array(nodes), edges=e, w=wt, parts=parts, q=qual); tmp.rename(p)
        print(v, q, round(time.time() - t1, 1), flush=True)
    print("worker", worker, "remaining", sum((not path(v, q).exists()) for i, (v, q, _) in enumerate(units) if i % n_workers == worker), flush=True)

def summary():
    R, meta = U.load(); rows = []
    for h, q, pos in U.units(R.index):
        if h != H: continue
        lab = None
        for v in VARIANTS:
            if not path(v, q).exists(): continue
            z = np.load(path(v, q)); nodes = list(z["nodes"]); lab = U.pit_labels(meta, q).reindex(nodes).to_numpy(object); e = z["edges"]; parts = z["parts"]
            rows.append(dict(quarter=q, variant=v, n_nodes=len(nodes), n_edges=len(e), ami_pit=np.mean([AMI(lab, p) for p in parts]), ami_sd_seed=np.std([AMI(lab, p) for p in parts], ddof=1),
                             within_sector=float((lab[e[:, 0]] == lab[e[:, 1]]).mean()), n_comm=np.mean([len(np.unique(p)) for p in parts]), modularity=float(z["q"].mean())))
        w = window(R, pos, H); nodes = list(w.columns); lab = U.pit_labels(meta, q).reindex(nodes).to_numpy(object); Cp = np.corrcoef(w.to_numpy(float).T); D = np.sqrt(2 * (1 - np.clip(Cp, -1, 1))); np.fill_diagonal(D, 0)
        Z = linkage(squareform(D, checks=False), "average"); zz = load_unit(H, q); k = int(round(np.mean([len(np.unique(p)) for p in zz["pearson_parts"]])))
        for kk, name in ((11, "hc11"), (k, "hcK")): rows.append(dict(quarter=q, variant=name, n_nodes=len(nodes), n_edges=0, ami_pit=AMI(lab, fcluster(Z, kk, "maxclust")), n_comm=kk))
    pd.DataFrame(rows).to_csv(C.TAB / "ext_summary.csv", index=False); print(pd.DataFrame(rows).groupby("variant")[["ami_pit", "within_sector", "n_comm", "modularity"]].mean().round(3).to_string())

if __name__ == "__main__":
    if sys.argv[1] == "summary": summary()
    else: run(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 1e9)
