"""Sector signature (cohesion and granularity) under strict point-in-time membership, 126-day windows.
A node enters a window only if it is an S&P 500 member on the window's last day (as in pipeline_v2.robust_pit). The Pearson and
market-residual TMFGs and their 20 Leiden runs are rebuilt on that subset with the pipeline's own functions, and the cohesion table
of RESULTS_LOCKED section 3 is recomputed with pipeline_v2.metrics.cohesion (point-in-time labels).
Usage (from the repo root): python experiments/rerun_2026-11-22/strict_cohesion.py <worker> <n_workers>   |   ... summary"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline_v2 import config as C, universe as U, membership as MB
from pipeline_v2.networks import window, market_residuals, tmfg_arrays, leiden_runs
from pipeline_v2.metrics import cohesion, hop_matrix
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
NAMES = {"pearson": "Pearson", "resid": "Market-residual"}

def run(worker, n_workers):
    R, meta = U.load(); dates, sets, _ = MB.load_history(); darr = np.array(dates, dtype="datetime64[ns]"); m = meta[meta.kept].set_index("node")
    tick = {n: [t.replace("-", ".") for t in str(a).split("/")] + ([b] if isinstance(b, str) and c == "member_alias" else []) for n, a, b, c in zip(m.index, m.node_tickers, m.file_ticker, m.membership)}
    units = [u for u in U.units(R.index) if u[0] == C.CANONICAL]
    for i, (h, q, pos) in enumerate(units):
        if i % n_workers != worker: continue
        f = OUT / f"_strict_{q}.csv"
        if f.exists(): continue                                   # resumable
        w = window(R, pos, h); cur = sets[int(np.searchsorted(darr, np.datetime64(R.index[pos - 1]), side="right")) - 1]
        keep = [n for n in w.columns if any(t in cur for t in tick[n])]; X = w[keep].to_numpy(float); N = len(keep)
        lab = U.pit_labels(meta, q).reindex(keep).where(lambda s: s.notna(), None).to_numpy(object); rows = []
        for layer, corr in (("pearson", np.corrcoef(X.T)), ("resid", np.corrcoef(market_residuals(X).T))):
            e, wt, _ = tmfg_arrays(corr, keep, False); parts, qual = leiden_runs(N, e, wt); D = hop_matrix(N, e)
            for r in cohesion(e, wt.astype(float), N, lab, D, parts[int(np.argmax(qual))]):
                mask = lab == r["sector"]; seeds = [pd.Series(p[mask]).value_counts() for p in parts]
                r.update(k_comm_seedmean=np.mean([len(s) for s in seeds]), top_share_seedmean=np.mean([s.iloc[0] / mask.sum() for s in seeds]))
                rows.append(dict(quarter=q, layer=layer, n_nodes=N, **r))
        tmp = f.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); tmp.rename(f); print(q, N, flush=True)

def summary():
    s = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("_strict_*.csv"))]); s.to_csv(OUT / "strict_cohesion_by_quarter.csv", index=False)
    lk = pd.read_csv(C.TAB / "sector_cohesion.csv"); lk = lk[(lk.horizon == C.CANONICAL) & (lk.scheme == "pit") & lk.layer.isin(NAMES)]
    cols = ["ies", "ies_lift", "conductance_w", "L_norm", "k_comm", "top_share"]; sp = lambda a, b: a.rank().corr(b.rank()); out, agree = [], []
    for layer, name in NAMES.items():
        a = lk[lk.layer == layer].groupby("sector")[["n"] + cols].mean(); b = s[s.layer == layer].groupby("sector")[["n"] + cols].mean()
        b["quarters"] = s[s.layer == layer].groupby("sector").size(); t = a.join(b, lsuffix="_ever", rsuffix="_strict")
        t.insert(0, "layer", name); out.append(t.reset_index().sort_values("ies_ever", ascending=False))
        row = dict(layer=name, quarters=s[s.layer == layer].quarter.nunique(), mean_nodes_strict=s[s.layer == layer].groupby("quarter").n_nodes.first().mean())
        for c in cols:
            row[f"rank_corr_{c}"] = sp(t[f"{c}_ever"], t[f"{c}_strict"])
            pq = lk[lk.layer == layer].merge(s[s.layer == layer], on=["quarter", "sector"], suffixes=("_e", "_s"))
            row[f"per_quarter_{c}_mean"] = pq.groupby("quarter")[[f"{c}_e", f"{c}_s"]].apply(lambda g: sp(g[f"{c}_e"], g[f"{c}_s"])).mean()
        agree.append(row)
    T = pd.concat(out); T.to_csv(OUT / "strict_cohesion_summary.csv", index=False); A = pd.DataFrame(agree); A.to_csv(OUT / "strict_cohesion_rank_agreement.csv", index=False)
    pd.set_option("display.width", 300)
    print(T[["sector", "layer", "quarters", "n_ever", "n_strict", "ies_ever", "ies_strict", "ies_lift_ever", "ies_lift_strict", "top_share_ever", "top_share_strict", "k_comm_ever", "k_comm_strict"]].round(3).to_string(index=False))
    print(); print(A.round(3).T.to_string())

if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else run(int(sys.argv[1]), int(sys.argv[2]))
