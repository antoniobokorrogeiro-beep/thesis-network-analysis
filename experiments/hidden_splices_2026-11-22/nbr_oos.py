"""Neighbour-correlation break detector. For each month-end t: residual (market-demeaned) returns; for every node present in
[t-252, t+126) take its 10 most correlated nodes over [t-252, t); compare mean correlation with them before vs over [t, t+126).
A company swap makes the old neighbours stop co-moving. Scores are standardised across nodes at each date (removes regime effects)."""
import sys, numpy as np, pandas as pd
MODE = sys.argv[1]; WB, WA, K = 252, 126, 10
raw = pd.read_csv("in/all_price_chunks_and_rescue.csv", parse_dates=["date"])
meta = pd.read_csv("in/node_metadata.csv"); kept = set(meta[meta.kept].node)
if MODE == "masked":
    R = pd.read_pickle("in/returns_by_node.pkl")  # user's own pipeline output
else:
    M = raw.pivot(index="date", columns="entity_id", values="return_daily").sort_index(); pos = pd.Series(np.arange(len(M)), index=M.index); cols = {}
    for e in M.columns:
        s = M[e]; p = pos[s.dropna().index].values; cuts = np.where(np.diff(p) > 20)[0]
        for k, (a, b) in enumerate(zip(np.r_[p[0], p[cuts + 1]], np.r_[p[cuts], p[-1]])):
            if f"{e}_{k}" in kept: c = np.full(len(M), np.nan); c[a:b + 1] = s.values[a:b + 1]; cols[f"{e}_{k}"] = c
    R = pd.DataFrame(cols, index=M.index)
R = R[[c for c in R.columns if c in kept]]; idx = R.index; X = np.log1p(R.where(R > -1).to_numpy(float)); X = X - np.nanmean(X, 1, keepdims=True)
nodes = np.array(R.columns); T = len(idx); out = []
NPC = int(sys.argv[2]) if len(sys.argv) > 2 else 5
def zc(A):
    A = A - np.nanmean(A, 0); A = np.nan_to_num(A); A = A / np.maximum(A.std(0), 1e-12)
    if NPC: U, S, Vt = np.linalg.svd(A, full_matrices=False); A = A - (U[:, :NPC] * S[:NPC]) @ Vt[:NPC]
    return A / np.maximum(np.sqrt((A ** 2).sum(0)), 1e-12)
for t in range(WB, T - WA + 1, 21):
    sel, bef, aft = X[t - WB:t - WA], X[t - WA:t], X[t:t + WA]
    ok = (np.isfinite(sel).mean(0) >= .9) & (np.isfinite(bef).mean(0) >= .9) & (np.isfinite(aft).mean(0) >= .9)
    if ok.sum() < 50: continue
    Zs, Zb, Za = zc(sel[:, ok]), zc(bef[:, ok]), zc(aft[:, ok]); Cs = Zs.T @ Zs; np.fill_diagonal(Cs, -9)
    top = np.argsort(-Cs, 1)[:, :K]; rr = np.arange(len(top))[:, None]
    mb = (Zb.T @ Zb)[rr, top].mean(1); ma = (Za.T @ Za)[rr, top].mean(1); drop = mb - ma
    z = (drop - np.median(drop)) / (np.subtract(*np.percentile(drop, [75, 25])) + 1e-12)
    out.append(pd.DataFrame(dict(node=nodes[ok], date=idx[t], nbr_before=mb, nbr_after=ma, drop=drop, z=z)))
d = pd.concat(out); d.to_csv(f"nbr_oos_{MODE}_pc{NPC}.csv.gz", index=False); print(d.describe())
