"""Two null checks on the canonical 126-day networks: (i) leverage terciles vs node centrality (Kruskal-Wallis, epsilon^2),
(ii) 'migrant winners' forward-return spread (legacy definition, point-in-time labels).  Usage: python -m pipeline_v2.nullchecks"""
import numpy as np, pandas as pd, igraph as ig
from scipy.stats import kruskal, ttest_ind, mannwhitneyu
from . import config as C, universe as U
from .metrics import load_unit

METRICS = ["degree", "betweenness", "closeness", "eigenvector", "clustering"]

def node_metrics(n, e, w, c, absolute):
    g = ig.Graph(n=n, edges=e.tolist()); d = np.sqrt(2 * (1 - (np.abs(c) if absolute else c))).clip(1e-9).tolist()
    return pd.DataFrame(dict(degree=g.degree(), betweenness=g.betweenness(weights=d), closeness=g.closeness(weights=d),
                             eigenvector=g.eigenvector_centrality(weights=w.tolist()), clustering=g.transitivity_local_undirected(mode="zero")))

def leverage_panel(meta):
    lev = pd.read_csv(C.LEVERAGE, usecols=["requested_ticker", "period_end", "total_debt_to_total_assets"], parse_dates=["period_end"]).dropna()
    raw = pd.read_csv(C.RAW, usecols=["entity_id", "ticker", "date"], parse_dates=["date"])
    tk = raw.groupby(["entity_id", "ticker"]).date.agg(["min", "max"]).reset_index()
    ok = meta[meta.kept & meta.label_source.isin(["vendor", "vendor_same_issuer"])]
    return lev.sort_values("period_end"), tk, ok.set_index("node")[["entity_id", "start", "end"]]

def leverage_asof(nodes, d, lev, tk, ok):
    out = {}; cut = d - pd.DateOffset(months=25); cur = lev[(lev.period_end <= d) & (lev.period_end >= cut)].drop_duplicates("requested_ticker", keep="last").set_index("requested_ticker")["total_debt_to_total_assets"]
    act = tk[(tk["min"] <= d)].sort_values("min").drop_duplicates("entity_id", keep="last").set_index("entity_id")["ticker"]
    for nd in nodes:
        if nd in ok.index:
            t = act.get(ok.at[nd, "entity_id"]); out[nd] = cur.get(t, np.nan) if t is not None else np.nan
    s = pd.Series(out, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    return s.clip(s.quantile(0.01), s.quantile(0.99)) if len(s) >= 3 else s

def leverage_check():
    R, meta = U.load(); lev, tk, ok = leverage_panel(meta); rows = []
    for h, q, pos in U.units(R.index):
        if h != C.CANONICAL: continue
        z = load_unit(h, q); nodes = z["nodes"]; L = leverage_asof(nodes, R.index[pos - 1], lev, tk, ok)
        band = pd.qcut(L.rank(method="first"), 3, labels=["Low", "Medium", "High"])
        for layer in ("pearson", "resid", "partial"):
            nm = node_metrics(len(nodes), z[f"{layer}_edges"], z[f"{layer}_w"].astype(float), z[f"{layer}_c"].astype(float), layer == "partial"); nm.index = nodes
            for m in METRICS:
                x = nm.loc[band.index, m]; groups = [x[band == b] for b in ("Low", "Medium", "High")]
                H, p = kruskal(*groups); n = len(x); eps = float(np.clip((H - 3 + 1) / (n - 3), 0, 1))
                rows.append(dict(quarter=q, layer=layer, metric=m, n=n, H=H, p=p, eps2=eps, mean_low=groups[0].mean(), mean_medium=groups[1].mean(), mean_high=groups[2].mean()))
    df = pd.DataFrame(rows); df.to_csv(C.TAB / "leverage_kw_quarterly.csv", index=False)
    s = df.groupby(["layer", "metric"]).agg(quarters=("p", "size"), sig_quarters=("p", lambda x: int((x < 0.05).sum())), median_n=("n", "median"), median_H=("H", "median"), median_p=("p", "median"),
                                            median_eps2=("eps2", "median"), max_eps2=("eps2", "max"), mean_low=("mean_low", "mean"), mean_medium=("mean_medium", "mean"), mean_high=("mean_high", "mean")).reset_index()
    s.to_csv(C.TAB / "leverage_kw_summary.csv", index=False); return s

def migrant_check(top_q=1 / 3, min_size=8, min_obs=20):
    R, meta = U.load(); un = [u for u in U.units(R.index) if u[0] == C.CANONICAL]; LR = np.log1p(R.where(R > -1)); frames = []
    for i, (h, q, pos) in enumerate(un):
        z = load_unit(h, q); nodes = list(z["nodes"]); part = z["pearson_parts"][int(np.argmax(z["pearson_q"]))]
        f = pd.DataFrame(dict(node=nodes, quarter=q, community=part, sector=U.pit_labels(meta, q).reindex(nodes).values))
        f["trailing"] = np.expm1(LR.iloc[pos - h:pos][nodes].sum()).values
        if i + 1 < len(un):
            fw = LR.iloc[pos:un[i + 1][2]][nodes]; r = np.expm1(fw.sum()); r[fw.notna().sum() < min_obs] = np.nan; f["forward"] = r.values
        else: f["forward"] = np.nan
        cs = f.groupby("community").agg(size=("node", "size"), dom=("sector", lambda s: s.dropna().value_counts().index[0] if s.notna().any() else None), trail=("trailing", "mean"))
        el = cs[cs["size"] >= min_size]; cs["high_mom"] = False; cs.loc[el.index[el.trail.rank(pct=True) >= 1 - top_q], "high_mom"] = True
        f = f.join(cs[["dom", "high_mom"]], on="community"); f["excess"] = f.forward - f.forward.mean(); frames.append(f)
    P = pd.concat(frames).sort_values(["node", "quarter"]); P["prev_dom"] = P.groupby("node").dom.shift(1)
    P["migrated"] = P.prev_dom.notna() & P.dom.notna() & (P.dom != P.prev_dom); P["mismatch"] = P.sector.notna() & P.dom.notna() & (P.sector != P.dom)
    P["signal"] = P.migrated & P.mismatch & P.high_mom & P.forward.notna(); V = P[P.forward.notna()]
    P.to_csv(C.TAB / "migrant_panel.csv", index=False); out = []
    for col in ("forward", "excess"):
        t, c = V.loc[V.signal, col], V.loc[~V.signal, col]; tt = ttest_ind(t, c, equal_var=False); mw = mannwhitneyu(t, c, alternative="two-sided")
        out.append(dict(outcome=col, treated_n=len(t), control_n=len(c), treated_mean=t.mean(), control_mean=c.mean(), mean_spread=t.mean() - c.mean(), treated_median=t.median(), control_median=c.median(),
                        treated_hit_rate=(t > 0).mean(), control_hit_rate=(c > 0).mean(), welch_t=tt.statistic, welch_p=tt.pvalue, mann_whitney_p=mw.pvalue, cliffs_delta=2 * mw.statistic / (len(t) * len(c)) - 1))
    qs = V.groupby("quarter").apply(lambda g: g.loc[g.signal, "excess"].mean() - g.loc[~g.signal, "excess"].mean()).dropna()
    out.append(dict(outcome="quarterly_spread_excess", treated_n=len(qs), mean_spread=qs.mean(), welch_t=qs.mean() / (qs.std(ddof=1) / np.sqrt(len(qs))), treated_hit_rate=(qs > 0).mean()))
    s = pd.DataFrame(out); s.to_csv(C.TAB / "migrant_test_summary.csv", index=False); return s

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(leverage_check().round(4).to_string()); print(migrant_check().round(4).to_string())
