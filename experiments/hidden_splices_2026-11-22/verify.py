"""For candidate (node, break date) pairs: does the break persist, and do the node's neighbours change? Usage: verify.py <mode> <cands.csv> <out.csv>"""
import sys, numpy as np, pandas as pd
MODE, CAND, OUT = sys.argv[1:4]; K = 10
meta = pd.read_csv("in/node_metadata.csv"); kept = meta[meta.kept].set_index("node")
if MODE == "masked":
    R = pd.read_pickle("in/returns_by_node.pkl")  # user's own pipeline output
else:
    raw = pd.read_csv("in/all_price_chunks_and_rescue.csv", parse_dates=["date"])
    M = raw.pivot(index="date", columns="entity_id", values="return_daily").sort_index(); pos = pd.Series(np.arange(len(M)), index=M.index); cols = {}
    for e in M.columns:
        s = M[e]; p = pos[s.dropna().index].values; cuts = np.where(np.diff(p) > 20)[0]
        for k, (a, b) in enumerate(zip(np.r_[p[0], p[cuts + 1]], np.r_[p[cuts], p[-1]])):
            if f"{e}_{k}" in kept.index: c = np.full(len(M), np.nan); c[a:b + 1] = s.values[a:b + 1]; cols[f"{e}_{k}"] = c
    R = pd.DataFrame(cols, index=M.index)
R = R[[c for c in R.columns if c in kept.index]]; idx = R.index; X = np.log1p(R.where(R > -1).to_numpy(float)); X = X - np.nanmean(X, 1, keepdims=True)
nodes = list(R.columns); col = {n: i for i, n in enumerate(nodes)}; T = len(idx)
sub = kept.sub_industry.reindex(nodes).fillna(kept.sector_static.reindex(nodes)).to_numpy(object)
def corrs(j, t0, t1):
    t0, t1 = max(t0, 0), min(t1, T); A = X[t0:t1]; ok = np.isfinite(A).mean(0) >= .8
    if not ok[j] or t1 - t0 < 60: return None
    A = np.nan_to_num(A - np.nanmean(A, 0)); A = A / np.maximum(np.sqrt((A ** 2).sum(0)), 1e-12); c = A.T @ A[:, j]; c[~ok] = np.nan; c[j] = np.nan; return c
rows = []
for x in pd.read_csv(CAND, parse_dates=["date"]).itertuples():
    if x.node not in col: continue
    j = col[x.node]; t = int(idx.searchsorted(x.date))
    c0 = corrs(j, t - 252, t)
    if c0 is None: continue
    old = np.argsort(-np.nan_to_num(c0, nan=-9))[:K]
    r = dict(node=x.node, date=x.date.date(), company=kept.at[x.node, "company"], sub_industry=sub[j], old_nbr_subind=pd.Series(sub[old]).mode()[0], old_corr=np.nanmean(c0[old]))
    for lab, a, b in (("after_0_6m", t, t + 126), ("after_6_12m", t + 126, t + 252), ("after_12_18m", t + 252, t + 378)):
        c = corrs(j, a, b); r[lab] = np.nanmean(c[old]) if c is not None else np.nan
    c1 = corrs(j, t, t + 252)
    if c1 is not None:
        new = np.argsort(-np.nan_to_num(c1, nan=-9))[:K]; r["new_nbr_subind"] = pd.Series(sub[new]).mode()[0]; r["overlap_old_new"] = len(set(old) & set(new)) / K
        r["new_corr"] = np.nanmean(c1[new]); r["new_nbrs"] = "; ".join(str(kept.at[nodes[i], "company"])[:22] for i in new[:5])
    r["old_nbrs"] = "; ".join(str(kept.at[nodes[i], "company"])[:22] for i in old[:5])
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT, index=False)
