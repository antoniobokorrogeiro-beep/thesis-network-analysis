"""Robustness check: strict point-in-time membership. A node enters a 126-day window only if it is an S&P 500 member on the
window's last day. Alignment and homophily only.  Usage: python -m pipeline_v2.robust_pit <worker> <n_workers> | merge"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import adjusted_mutual_info_score as AMI
from . import config as C, universe as U, membership as MB
from .networks import window, market_residuals, lw_partial, tmfg_arrays, leiden_runs

def run(worker, n_workers):
    R, meta = U.load(); dates, sets, _ = MB.load_history(); darr = np.array(dates, dtype="datetime64[ns]"); m = meta[meta.kept].set_index("node"); rows = []
    tick = {n: [t.replace("-", ".") for t in str(a).split("/")] + ([b] if isinstance(b, str) and c == "member_alias" else []) for n, a, b, c in zip(m.index, m.node_tickers, m.file_ticker, m.membership)}
    for i, (h, q, pos) in enumerate([u for u in U.units(R.index) if u[0] == C.CANONICAL]):
        if i % n_workers != worker: continue
        w = window(R, pos, h); cur = sets[int(np.searchsorted(darr, np.datetime64(R.index[pos - 1]), side="right")) - 1]
        keep = [n for n in w.columns if any(t in cur for t in tick[n])]; X = w[keep].to_numpy(float); N = len(keep); lab = U.pit_labels(meta, q).reindex(keep).to_numpy(object)
        for layer, corr, ab in (("pearson", np.corrcoef(X.T), False), ("resid", np.corrcoef(market_residuals(X).T), False), ("partial", lw_partial(X)[0], True)):
            e, wt, _ = tmfg_arrays(corr, keep, ab); parts, _ = leiden_runs(N, e, wt)
            rows.append(dict(horizon=h, quarter=q, layer=layer, n_nodes=N, index_constituents=len(cur), ami_pit_mean=np.mean([AMI(lab, p) for p in parts]), within_sector_pit=float((lab[e[:, 0]] == lab[e[:, 1]]).mean())))
    pd.DataFrame(rows).to_csv(C.TAB / f"_robust_pit_part{worker}.csv", index=False)

if __name__ == "__main__":
    if sys.argv[1] == "merge":
        parts = sorted(C.TAB.glob("_robust_pit_part*.csv")); pd.concat([pd.read_csv(p) for p in parts]).sort_values(["quarter", "layer"]).to_csv(C.TAB / "robustness_point_in_time_membership.csv", index=False)
    else: run(int(sys.argv[1]), int(sys.argv[2]))
