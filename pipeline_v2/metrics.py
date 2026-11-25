"""Stage B: alignment (AMI, static vs point-in-time GICS), homophily, sector cohesion, sector-pair mixing, event groups.
Usage: python -m pipeline_v2.metrics <horizon>   (writes tables/<name>_<horizon>.csv);  python -m pipeline_v2.metrics merge"""
import sys, numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.metrics import adjusted_mutual_info_score as AMI
from . import config as C, universe as U

def load_unit(h, q):
    z = np.load(C.NET / str(h) / f"{q}.npz", allow_pickle=False); return {k: z[k] for k in z.files}

def hop_matrix(n, e):
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); A = (A + A.T).tocsr()
    return shortest_path(A, method="D", unweighted=True, directed=False)

def group_mixing(e, deg, groups):
    """Edges between label groups vs configuration-model expectation. groups: object array, None = ungrouped."""
    m2 = deg.sum(); a, b = groups[e[:, 0]], groups[e[:, 1]]; labs = sorted({g for g in groups if g is not None}); rows = []
    vol = {g: deg[groups == g].sum() for g in labs}
    for i, s in enumerate(labs):
        for r in labs[i:]:
            obs = int(((a == s) & (b == r)).sum() + (((a == r) & (b == s)).sum() if r != s else 0))
            exp = vol[s] * vol[r] / m2 if r != s else vol[s] ** 2 / (2 * m2)
            rows.append((s, r, obs, exp, obs / exp if exp > 0 else np.nan))
    return rows

def cohesion(e, w, n, lab, D, best_part):
    deg = np.bincount(e.ravel(), minlength=n).astype(float); stg = np.bincount(e[:, 0], w, n) + np.bincount(e[:, 1], w, n)
    a, b = lab[e[:, 0]], lab[e[:, 1]]; m2 = deg.sum(); Lall = D[np.triu_indices(n, 1)].mean(); rows = []
    for s in sorted({x for x in lab if x is not None}):
        mask = lab == s; ns = int(mask.sum())
        if ns < 3: continue
        ins = (a == s) & (b == s); cut = (a == s) ^ (b == s); vol = deg[mask].sum()
        ies = 2 * ins.sum() / vol; exp = vol / m2
        vw = stg[mask].sum(); cond = w[cut].sum() / min(vw, stg.sum() - vw)
        idx = np.where(mask)[0]; Ls = D[np.ix_(idx, idx)][np.triu_indices(ns, 1)].mean()
        cm = pd.Series(best_part[mask]).value_counts()
        rows.append(dict(sector=s, n=ns, ies=ies, ies_expected=exp, ies_lift=ies / exp, conductance_w=cond, L_norm=Ls / Lall,
                         mean_degree=deg[mask].mean(), k_comm=len(cm), top_share=cm.iloc[0] / ns))
    return rows

def event_groups(nodes_meta):
    n = nodes_meta[nodes_meta.kept].set_index("node"); g = pd.Series(None, index=n.index, dtype=object)
    g[n.sector_static == "Information Technology"] = "IT"; g[n.sector_static == "Consumer Discretionary"] = "CD"
    cs = n.sector_static == "Communication Services"
    g[cs & (n.cs_legacy_sector == C.TELECOM)] = "CS_telecom"; g[cs & (n.cs_legacy_sector == "Consumer Discretionary")] = "CS_media"
    g[cs & (n.cs_legacy_sector == "Information Technology")] = "CS_interactive"
    return g

def run(h):
    R, meta = U.load(); static = U.static_labels(meta); evg = event_groups(meta)
    ami_rows, sum_rows, coh_rows, pair_rows, ev_rows = [], [], [], [], []
    for hh, q, pos in U.units(R.index):
        if hh != h: continue
        z = load_unit(h, q); nodes = z["nodes"]; n = len(nodes); pit = U.pit_labels(meta, q)
        labs = {"static": static.reindex(nodes).where(lambda s: s.notna(), None).to_numpy(object), "pit": pit.reindex(nodes).where(lambda s: s.notna(), None).to_numpy(object)}
        eg = evg.reindex(nodes).where(lambda s: s.notna(), None).to_numpy(object)
        for layer in C.LAYERS:
            e, w, parts, qual = z[f"{layer}_edges"], z[f"{layer}_w"].astype(float), z[f"{layer}_parts"], z[f"{layer}_q"]
            best = parts[int(np.argmax(qual))]; deg = np.bincount(e.ravel(), minlength=n).astype(float); D = hop_matrix(n, e)
            tri = None; base = dict(horizon=h, quarter=q, layer=layer)
            srow = dict(base, n_nodes=n, n_edges=len(e), mean_modularity=qual.mean(), mean_n_comm=np.mean([len(np.unique(p)) for p in parts]),
                        seed_consistency_ami=np.mean([AMI(parts[s], parts[s + 1]) for s in range(len(parts) - 1)]), mean_path_hops=D[np.triu_indices(n, 1)].mean())
            for scheme, lab in labs.items():
                ok = np.array([x is not None for x in lab]); vals = [AMI(lab[ok], p[ok]) for p in parts]
                for s, v in enumerate(vals): ami_rows.append(dict(base, scheme=scheme, seed=s, ami=v, n_comm=len(np.unique(parts[s]))))
                a, b = lab[e[:, 0]], lab[e[:, 1]]; both = np.array([x is not None and y is not None for x, y in zip(a, b)])
                cnt = pd.Series(lab[ok]).value_counts(); nn = cnt.sum()
                srow.update({f"ami_{scheme}_mean": np.mean(vals), f"ami_{scheme}_sd": np.std(vals, ddof=1), f"ami_{scheme}_best": AMI(lab[ok], best[ok]), f"n_labelled_{scheme}": int(ok.sum()),
                             f"n_sectors_{scheme}": int(len(cnt)), f"within_sector_{scheme}": float((a[both] == b[both]).mean()), f"within_expected_{scheme}": float((cnt * (cnt - 1)).sum() / (nn * (nn - 1)))})
                for r in cohesion(e, w, n, lab, D, best): coh_rows.append(dict(base, scheme=scheme, **r))
            sum_rows.append(srow)
            for s, r, obs, exp, lift in group_mixing(e, deg, labs["static"]): pair_rows.append(dict(base, a=s, b=r, edges=obs, expected=exp, lift=lift))
            for s, r, obs, exp, lift in group_mixing(e, deg, eg): ev_rows.append(dict(base, a=s, b=r, edges=obs, expected=exp, lift=lift))
        print(h, q, flush=True)
    C.TAB.mkdir(parents=True, exist_ok=True)
    for name, rows in (("ami_by_seed", ami_rows), ("unit_summary", sum_rows), ("sector_cohesion", coh_rows), ("sector_pair_mixing", pair_rows), ("event_group_mixing", ev_rows)):
        pd.DataFrame(rows).to_csv(C.TAB / f"{name}_{h}.csv", index=False)

def merge():
    for name in ("ami_by_seed", "unit_summary", "sector_cohesion", "sector_pair_mixing", "event_group_mixing"):
        df = pd.concat([pd.read_csv(C.TAB / f"{name}_{h}.csv", keep_default_na=False, na_values=[""]) for h in C.HORIZONS])
        df["layer"] = df["layer"].replace("null", "shuffled")   # "null" is parsed as NaN by pandas readers
        df.to_csv(C.TAB / f"{name}.csv", index=False)
    # scalars stored at build time
    rows = []
    for h in C.HORIZONS:
        for p in sorted((C.NET / str(h)).glob("*.npz")):
            z = np.load(p); rows.append(dict(horizon=h, quarter=p.stem, start=str(z["start"]), end=str(z["end"]), n_nodes=int(z["n_nodes"]), mean_rho_pearson=float(z["mean_rho_pearson"]),
                                             mean_rho_resid=float(z["mean_rho_resid"]), mean_abs_partial=float(z["mean_abs_partial"]), lam1_share=float(z["lam1_share"]), lw_shrinkage=float(z["lw_shrinkage"])))
    pd.DataFrame(rows).to_csv(C.TAB / "window_scalars.csv", index=False)

if __name__ == "__main__":
    merge() if sys.argv[1] == "merge" else run(int(sys.argv[1]))
