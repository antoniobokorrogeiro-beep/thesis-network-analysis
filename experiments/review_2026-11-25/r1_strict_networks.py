"""R1 (supervisor point 1): 126-day Pearson and market-residual networks on strict point-in-time members only
(a node enters a window only if it is an S&P 500 member on the window's last day), same membership rule as
pipeline_v2/robust_pit.py, same TMFG + 20-seed Leiden. Saved as networks/strict/<quarter>.npz with the keys of the main
networks, so card and forecast code can read them unchanged.  Usage: python r1_strict_networks.py <worker> <n_workers>"""
from rcommon import *
from pipeline_v2 import membership as MB
from pipeline_v2.networks import window, market_residuals, tmfg_arrays, leiden_runs
w_, nw_ = int(sys.argv[1]), int(sys.argv[2])
R, meta = U.load(); dates, sets, _ = MB.load_history(); darr = np.array(dates, dtype="datetime64[ns]"); m = meta[meta.kept].set_index("node")
tick = {n: [t.replace("-", ".") for t in str(a).split("/")] + ([b] if isinstance(b, str) and c == "member_alias" else [])
        for n, a, b, c in zip(m.index, m.node_tickers, m.file_ticker, m.membership)}
(NETS / "strict").mkdir(parents=True, exist_ok=True)
for i, (h, q, pos) in enumerate([u for u in U.units(R.index) if u[0] == 126]):
    p = NETS / "strict" / f"{q}.npz"
    if i % nw_ != w_ or p.exists(): continue
    w = window(R, pos, h); cur = sets[int(np.searchsorted(darr, np.datetime64(R.index[pos - 1]), side="right")) - 1]
    keep = [n for n in w.columns if any(t in cur for t in tick[n])]; X = w[keep].to_numpy(float); N = len(keep); out = dict(nodes=np.array(keep))
    for layer, corr in (("pearson", np.corrcoef(X.T)), ("resid", np.corrcoef(market_residuals(X).T))):
        e, wt, _ = tmfg_arrays(corr, keep, False); parts, qual = leiden_runs(N, e, wt)
        out[f"{layer}_edges"], out[f"{layer}_w"], out[f"{layer}_parts"], out[f"{layer}_q"] = e, wt, parts, qual
    tmp = p.with_name(p.stem + ".tmp.npz"); np.savez_compressed(tmp, **out); tmp.rename(p); print(q, N, flush=True)
print("worker", w_, "done", flush=True)
