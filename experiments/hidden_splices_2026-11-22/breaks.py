"""Hidden-splice scan: structural breaks inside each node's return series (local data only).
Usage: python breaks.py <data_dir> <out_dir> <mode>   mode = masked (locked nodes) | unmasked (gap split only, for calibration)"""
import sys, numpy as np, pandas as pd
D, OUT, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
W = 126; GAP = 20; STEP = 5  # returns_by_node.pkl is the user's own pipeline output

raw = pd.read_csv(f"{D}/all_price_chunks_and_rescue.csv", parse_dates=["date"])
meta = pd.read_csv(f"{D}/node_metadata.csv", parse_dates=["start", "end"])
kept = meta[meta.kept].set_index("node")
if MODE == "masked":
    R = pd.read_pickle(f"{D}/returns_by_node.pkl")
else:  # rebuild gap segments without splice masks, for kept nodes only
    M = raw.pivot(index="date", columns="entity_id", values="return_daily").sort_index()
    pos = pd.Series(np.arange(len(M)), index=M.index); cols = {}
    for e in M.columns:
        s = M[e]; p = pos[s.dropna().index].values; cuts = np.where(np.diff(p) > GAP)[0]
        for k, (a, b) in enumerate(zip(np.r_[p[0], p[cuts + 1]], np.r_[p[cuts], p[-1]])):
            n = f"{e}_{k}"
            if n in kept.index or MODE == "unmasked_all":
                c = pd.Series(np.nan, index=M.index); c.iloc[a:b + 1] = s.iloc[a:b + 1].values; cols[n] = c
    R = pd.DataFrame(cols)
R = R.where(R > -1)
nodes = [n for n in R.columns if n in kept.index]
R = R[nodes]; idx = R.index; T = len(idx)
X = np.log1p(R.to_numpy(float))
# market = cross-sectional mean; residual with beta 1 (profile only)
mkt = np.nanmean(X, 1)
E = X - mkt[:, None]
# group indices: sub-industry where it has >= 4 nodes, else sector
grp = kept.loc[nodes, "sub_industry"].fillna("")
sec = kept.loc[nodes, "sector_static"].fillna("NA")
cnt = grp.value_counts(); g = np.where(grp.map(cnt).fillna(0) >= 4, grp, "SEC:" + sec)
G = sorted(set(g)); gi = np.array([G.index(x) for x in g]); K = len(G)
Ez = np.nan_to_num(E); Ep = ~np.isnan(E)
S = np.zeros((T, K)); C = np.zeros((T, K))
for k in range(K):
    S[:, k] = Ez[:, gi == k].sum(1); C[:, k] = Ep[:, gi == k].sum(1)

def csum(a):
    z = np.zeros((1,) + a.shape[1:]); return np.concatenate([z, np.cumsum(a, 0)], 0)

def win(cs, t0, t1):  # sum over [t0, t1)
    return cs[t1] - cs[t0]

ts = np.arange(W, T - W + 1, STEP)
rows = []; series = []
vol = None
try:
    v = pd.read_csv(f"{D}/daily_volume_2004_2024.csv", parse_dates=["date"])
    tk = raw[["entity_id", "ticker", "date"]]
    vol = tk.merge(v, on=["ticker", "date"], how="left")
    vol = vol.drop_duplicates(["entity_id", "date"]).pivot(index="date", columns="entity_id", values="volume").reindex(idx)
except Exception as ex:
    print("volume skipped", ex)

for j, n in enumerate(nodes):
    x = E[:, j]; m = ~np.isnan(x)
    if m.sum() < 2 * W + 20: continue
    xz = np.where(m, x, 0.0); xr = np.where(m, X[:, j], 0.0); mk = np.where(m, mkt, 0.0)
    # leave-one-out group index
    I = S.copy(); Cn = C.copy(); I[:, gi[j]] -= xz; Cn[:, gi[j]] -= m
    I = np.where(Cn > 0, I / np.maximum(Cn, 1), 0.0) * m[:, None]
    cm = csum(m.astype(float)); cx = csum(xz); cxx = csum(xz ** 2)
    cI = csum(I); cII = csum(I ** 2); cxI = csum(xz[:, None] * I)
    cr = csum(xr); crr = csum(xr ** 2); cmk = csum(mk); cmm = csum(mk ** 2); crm = csum(xr * mk)
    ok = np.zeros(len(ts), bool); prof = np.full(len(ts), np.nan); dbeta = prof.copy(); dvol = prof.copy(); dvlm = prof.copy(); l2 = prof.copy(); own = prof.copy(); mx = prof.copy()
    def corrvec(t0, t1):
        nn = win(cm, t0, t1); sx = win(cx, t0, t1); sxx = win(cxx, t0, t1); sI = win(cI, t0, t1); sII = win(cII, t0, t1); sxI = win(cxI, t0, t1)
        cov = sxI - sx * sI / nn; vx = sxx - sx ** 2 / nn; vI = sII - sI ** 2 / nn
        return cov / np.sqrt(np.maximum(vx * vI, 1e-18)), nn
    def beta_sd(t0, t1):
        nn = win(cm, t0, t1); sr = win(cr, t0, t1); srr = win(crr, t0, t1); sm = win(cmk, t0, t1); smm = win(cmm, t0, t1); srm = win(crm, t0, t1)
        cov = srm - sr * sm / nn; vm = smm - sm ** 2 / nn; vr = srr - sr ** 2 / nn
        return cov / max(vm, 1e-18), np.sqrt(max(vr, 1e-18) / nn)
    vv = None
    if vol is not None:
        e = int(n.split("_")[0]); vv = np.log(np.where(vol[e].to_numpy(float) > 0, vol[e].to_numpy(float), np.nan)) if e in vol.columns else None
    for i, t in enumerate(ts):
        a, nb = corrvec(t - W, t); b, na = corrvec(t, t + W)
        if nb < 0.9 * W or na < 0.9 * W: continue
        ok[i] = True; prof[i] = 1 - np.corrcoef(a, b)[0, 1]; l2[i] = np.sqrt(np.nansum((a - b) ** 2)); own[i] = abs(a[gi[j]] - b[gi[j]]); mx[i] = np.nanmax(np.abs(a - b))
        b1, s1 = beta_sd(t - W, t); b2, s2 = beta_sd(t, t + W)
        dbeta[i] = abs(b2 - b1); dvol[i] = abs(np.log(s2 / s1))
        if vv is not None:
            p1 = vv[t - W:t]; p2 = vv[t:t + W]; p1 = p1[np.isfinite(p1) & m[t - W:t]]; p2 = p2[np.isfinite(p2) & m[t:t + W]]
            if len(p1) > W / 2 and len(p2) > W / 2: dvlm[i] = abs(np.median(p2) - np.median(p1))
    if not ok.any(): continue
    series.append(pd.DataFrame(dict(node=n, date=idx[ts], prof=prof, l2=l2, own=own, mx=mx, dbeta=dbeta, dvol=dvol, dvlm=dvlm)).dropna(subset=["l2"]))
    for name, s in (("prof", prof), ("l2", l2), ("own", own), ("mx", mx), ("dbeta", dbeta), ("dvol", dvol), ("dvlm", dvlm)):
        if np.all(np.isnan(s)): continue
        i = int(np.nanargmax(s)); rows.append(dict(node=n, stat=name, value=float(s[i]), date=idx[ts[i]].date(), median=float(np.nanmedian(s)), z=float((s[i] - np.nanmedian(s)) / (np.nanpercentile(s, 75) - np.nanpercentile(s, 25) + 1e-12))))
    # biggest one-day absolute log return
    t = int(np.nanargmax(np.abs(np.where(m, X[:, j], np.nan)))); rows.append(dict(node=n, stat="jump", value=float(abs(X[t, j])), date=idx[t].date(), median=np.nan))
    if j % 100 == 0: print(j, n, flush=True)
pd.concat(series).to_csv(f"{OUT}/series_{MODE}.csv.gz", index=False)
d = pd.DataFrame(rows); d.to_csv(f"{OUT}/breaks_{MODE}.csv", index=False); print(d.groupby("stat").value.describe())
