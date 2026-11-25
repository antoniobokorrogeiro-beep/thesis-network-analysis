"""Granularity over all 20 Leiden partitions instead of the best-modularity one.
For every 126-day network, layer (Pearson, market-residual) and sector (point-in-time labels): number of communities the sector
spreads over and the share in its largest community, per seed. Reports the seed mean against the best-modularity run used in
RESULTS_LOCKED section 3. Reads the locked networks only; nothing is rebuilt.
Usage (from the repo root): python experiments/rerun_2026-11-22/granularity_seeds.py"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline_v2 import config as C, universe as U
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
H = C.CANONICAL; LAYERS = {"pearson": "Pearson", "resid": "Market-residual"}

meta = pd.read_csv(C.V2 / "node_metadata.csv"); rows = []
for f in sorted((C.NET / str(H)).glob("*.npz")):
    q = f.stem; z = np.load(f); nodes = z["nodes"]
    lab = U.pit_labels(meta, q).reindex(nodes).where(lambda s: s.notna(), None).to_numpy(object)
    for layer in LAYERS:
        parts, qual = z[f"{layer}_parts"], z[f"{layer}_q"]; best = int(np.argmax(qual))
        for s in sorted({x for x in lab if x is not None}):
            m = lab == s; ns = int(m.sum())
            if ns < 3: continue                       # same rule as pipeline_v2.metrics.cohesion
            for k in range(len(parts)):
                cm = pd.Series(parts[k][m]).value_counts()
                rows.append(dict(quarter=q, layer=layer, sector=s, n=ns, seed=k, best=(k == best), k_comm=len(cm), top_share=cm.iloc[0] / ns))
d = pd.DataFrame(rows); d.to_csv(OUT / "granularity_by_seed.csv", index=False)

sp = lambda a, b: a.rank().corr(b.rank())
summ, ranks = [], []
for layer, name in LAYERS.items():
    x = d[d.layer == layer]
    seedmean = x.groupby(["quarter", "sector"])[["k_comm", "top_share"]].mean()
    seedsd = x.groupby(["quarter", "sector"])[["k_comm", "top_share"]].std(ddof=1)
    best = x[x.best].set_index(["quarter", "sector"])[["k_comm", "top_share"]]
    g = pd.DataFrame({"quarters": best.groupby("sector").size(),
                      "k_comm_best": best.k_comm.groupby("sector").mean(), "k_comm_seedmean": seedmean.k_comm.groupby("sector").mean(),
                      "k_comm_seed_sd": seedsd.k_comm.groupby("sector").mean(),
                      "top_share_best": best.top_share.groupby("sector").mean(), "top_share_seedmean": seedmean.top_share.groupby("sector").mean(),
                      "top_share_seed_sd": seedsd.top_share.groupby("sector").mean()})
    g.insert(0, "layer", name); summ.append(g.reset_index().sort_values("top_share_seedmean", ascending=False))
    per_q = pd.DataFrame({"k": [sp(best.loc[qq].k_comm, seedmean.loc[qq].k_comm) for qq in best.index.unique("quarter")],
                          "t": [sp(best.loc[qq].top_share, seedmean.loc[qq].top_share) for qq in best.index.unique("quarter")]})
    ranks.append(dict(layer=name, rank_corr_k_comm=sp(g.k_comm_best, g.k_comm_seedmean), rank_corr_top_share=sp(g.top_share_best, g.top_share_seedmean),
                      per_quarter_rank_corr_top_share_mean=per_q.t.mean(), per_quarter_rank_corr_top_share_min=per_q.t.min(),
                      mean_abs_diff_top_share=(g.top_share_best - g.top_share_seedmean).abs().mean(), mean_abs_diff_k_comm=(g.k_comm_best - g.k_comm_seedmean).abs().mean()))
S = pd.concat(summ); S.to_csv(OUT / "granularity_summary.csv", index=False); Rk = pd.DataFrame(ranks); Rk.to_csv(OUT / "granularity_rank_agreement.csv", index=False)
pd.set_option("display.width", 250); print(S.round(3).to_string(index=False)); print(); print(Rk.round(3).to_string(index=False))
