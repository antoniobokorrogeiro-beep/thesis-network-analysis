"""Finding 6 stress tests, round 2 (126-day windows; nothing here is locked). Adds to f6_checks.py:
B  sector-pair block mean of past correlation (bm): a richer GICS baseline than one same-sector dummy
P  placebo: communities permuted inside each sector, now tested on top of bm
T  target definitions: raw returns, rank (Spearman) correlation, two-quarter target; cross-sectional R2 beside the level R2
S  stock level: next-quarter correlation with own community vs own sector (leave-one-out means)
X  exits: stocks that leave their sector's communities (20 seeds, non-overlapping windows): returns during and after
Usage (repo root): python experiments/f6_checks_2026-11-18/f6_round2.py run <worker> <n_workers> | summary"""
import sys, pathlib, pickle, zlib, collections, numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pipeline_v2 import universe as U
from pipeline_v2.metrics import load_unit
from pipeline_v2.networks import market_residuals
from pipeline_v2.checks import nw_t
OUT = pathlib.Path(__file__).resolve().parent / "out2"; OUT.mkdir(exist_ok=True); H = 126
L3 = ["lag", "lag2", "lag3"]
MODELS = {
    "G": ("y", ["g"]), "GC": ("y", ["g", "c"]), "GL": ("y", ["g", "lag"]), "GLC": ("y", ["g", "lag", "c"]),
    "GB": ("y", ["g", "bm"]), "GBC": ("y", ["g", "bm", "c"]), "GBL": ("y", ["g", "bm", "lag"]), "GBLC": ("y", ["g", "bm", "lag", "c"]),
    "GBL3": ("y", ["g", "bm"] + L3), "GBL3C": ("y", ["g", "bm"] + L3 + ["c"]), "GSBL3": ("y", ["g", "s", "bm"] + L3), "GSBL3C": ("y", ["g", "s", "bm"] + L3 + ["c"]), "GSBL3CE": ("y", ["g", "s", "bm"] + L3 + ["c", "e"]),
    "GBCperm": ("y", ["g", "bm", "cperm"]), "GBLCperm": ("y", ["g", "bm", "lag", "cperm"]), "GBCnull": ("y", ["g", "bm", "cnull"]),
    "rG": ("yraw", ["g"]), "rGC": ("yraw", ["g", "c"]), "rGL": ("yraw", ["g", "lagraw"]), "rGLC": ("yraw", ["g", "lagraw", "c"]), "rGBL": ("yraw", ["g", "bm", "lagraw"]), "rGBLC": ("yraw", ["g", "bm", "lagraw", "c"]),
    "sG": ("ys", ["g"]), "sGC": ("ys", ["g", "c"]), "sGBL": ("ys", ["g", "bm", "lag"]), "sGBLC": ("ys", ["g", "bm", "lag", "c"]),
}
MODELS2 = {"2G": ["g"], "2GC": ["g", "c"], "2GBL": ["g", "bm", "lag"], "2GBLC": ["g", "bm", "lag", "c"], "2GBL3": ["g", "bm"] + L3, "2GBL3C": ["g", "bm"] + L3 + ["c"]}

def fit(X, feats, y): A = np.column_stack([np.ones(len(y))] + [X[k] for k in feats]); return np.linalg.lstsq(A, y, rcond=None)[0]
def pred(b, X, feats): return b[0] + sum(b[i + 1] * X[k] for i, k in enumerate(feats))
def r2(y, p, ybar): return 1 - ((y - p) ** 2).sum() / ((y - ybar) ** 2).sum()
def r2cs(y, p): yc = y - y.mean(); pc = p - p.mean(); return 1 - ((yc - pc) ** 2).sum() / (yc ** 2).sum()
def comember(P):
    co = np.zeros((P.shape[1], P.shape[1]))
    for p in P: co += p[:, None] == p[None, :]
    return co / len(P)
def block_mean(M, codes):
    n = len(codes); k = codes.max() + 1; Z = np.zeros((n, k)); Z[np.arange(n), codes] = 1; M0 = M.copy(); np.fill_diagonal(M0, 0); S = Z.T @ M0 @ Z; sz = Z.sum(0); cnt = np.outer(sz, sz) - np.diag(sz)
    B = np.where(cnt > 0, S / np.maximum(cnt, 1), np.trace(S) / max(np.trace(cnt), 1)); return B[codes][:, codes]
def cor(a, b): return np.corrcoef(a, b)[0, 1]

def unit(R, meta, un, i):
    (_, q, pos), (_, q1, pos1) = un[i], un[i + 1]; z = load_unit(H, q); nodes = z["nodes"]; lab = U.pit_labels(meta, q).reindex(nodes)
    tgt = R.iloc[pos:pos1][list(nodes)]; keep = (tgt.notna().all() & lab.notna()).to_numpy() & (tgt.var().to_numpy() > 1e-12); pos2 = un[i + 2][2] if i + 2 < len(un) else None
    ix = np.where(keep)[0]; n = len(ix); iu = np.triu_indices(n, 1); Traw = tgt.iloc[:, ix].to_numpy(float); Yr = market_residuals(Traw); l = lab.to_numpy(object)[ix]; codes = pd.factorize(l)[0]
    sub = meta.set_index("node").sub_industry.reindex(nodes).to_numpy(object)[ix]; has = np.array([isinstance(v, str) for v in sub])
    lagw = R.iloc[pos - H:pos][list(nodes[ix])].to_numpy(float); Lm = np.corrcoef(market_residuals(lagw).T); lag = Lm[iu]
    X = dict(g=(l[:, None] == l[None, :])[iu].astype(float), s=((sub[:, None] == sub[None, :]) & has[:, None] & has[None, :])[iu].astype(float), lag=lag, lag2=lag ** 2, lag3=lag ** 3, lagraw=np.corrcoef(lagw.T)[iu], bm=block_mean(Lm, codes)[iu])
    P = z["resid_parts"][:, ix]; X["c"] = comember(P)[iu]; X["cnull"] = comember(z["null_parts"][:, ix])[iu]
    rng = np.random.RandomState(zlib.crc32(q.encode()) % (2 ** 31)); Pp = P.copy()
    for p in Pp:
        for sec in range(codes.max() + 1): idx = np.where(codes == sec)[0]; p[idx] = p[idx][rng.permutation(len(idx))]
    X["cperm"] = comember(Pp)[iu]
    A = np.zeros((len(nodes), len(nodes)), bool); e = z["resid_edges"]; A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = True; X["e"] = A[np.ix_(ix, ix)][iu].astype(float)
    Y = dict(y=np.corrcoef(Yr.T)[iu], yraw=np.corrcoef(Traw.T)[iu], ys=np.corrcoef(rankdata(Yr, axis=0).T)[iu])
    if pos2 is not None:
        t2 = R.iloc[pos:pos2][list(nodes[ix])]; ok2 = t2.notna().all().to_numpy() & (t2.var().to_numpy() > 1e-12); full = np.full((n, n), np.nan); j = np.where(ok2)[0]; full[np.ix_(j, j)] = np.corrcoef(market_residuals(t2.iloc[:, j].to_numpy(float)).T); Y["y2"] = full[iu]
    # matched cells: same-sector pairs, residual of lag after removing the block mean is not used here; cells by decile of lag AND block (sector) handled in summary through bm deciles
    cm = X["c"] >= 0.5; rowsF = []; dl = np.digitize(lag, np.quantile(lag, np.arange(0.1, 1, 0.1))); same = X["g"] == 1; db = np.zeros(len(lag), int); db[same] = np.digitize(X["bm"][same], np.quantile(X["bm"][same], [0.2, 0.4, 0.6, 0.8]))
    for d in range(10):
        for b_ in range(5):
            for ci in (1, 0):
                m = same & (dl == d) & (db == b_) & (cm == bool(ci))
                if m.any(): rowsF.append(dict(quarter=q, lag_decile=d, block_quintile=b_, c=ci, n=int(m.sum()), y=Y["y"][m].mean(), lag=lag[m].mean()))
    # stock level
    best = P[int(np.argmax(z["resid_q"]))]; secs = range(codes.max() + 1); idx_s = {s_: np.where(codes == s_)[0] for s_ in secs}; S_ = {s_: Yr[:, idx_s[s_]].sum(1) for s_ in secs}; idx_c = {c_: np.where(best == c_)[0] for c_ in set(best)}; C_ = {c_: Yr[:, idx_c[c_]].sum(1) for c_ in idx_c}
    dom = {c_: np.bincount(codes[idx_c[c_]]).argmax() for c_ in idx_c}; own = np.full(n, np.nan); com = np.full(n, np.nan); host = np.full(n, np.nan); mis = np.zeros(n, bool)
    for k in range(n):
        s_, c_ = codes[k], best[k]; ms, mc = len(idx_s[s_]), len(idx_c[c_])
        if ms > 1: own[k] = cor(Yr[:, k], (S_[s_] - Yr[:, k]) / (ms - 1))
        if mc > 1: com[k] = cor(Yr[:, k], (C_[c_] - Yr[:, k]) / (mc - 1))
        if dom[c_] != s_: mis[k] = True; host[k] = cor(Yr[:, k], S_[dom[c_]] / len(idx_s[dom[c_]]))
    ok = ~np.isnan(own) & ~np.isnan(com)
    rowG = dict(quarter=q, n=n, n_away=int(mis.sum()), all_own_sector=own[ok].mean(), all_own_community=com[ok].mean(), all_com_gt_sec=(com[ok] > own[ok]).mean(), away_own_sector=own[ok & mis].mean(), away_own_community=com[ok & mis].mean(), away_host_sector=np.nanmean(host[mis]),
                away_com_gt_sec=(com[ok & mis] > own[ok & mis]).mean(), home_own_sector=own[ok & ~mis].mean(), home_own_community=com[ok & ~mis].mean())
    # exit panel: host sector of each stock in each of the 20 runs
    hs = np.empty(P.shape, int); sh = np.empty(P.shape)
    for r_, p in enumerate(P):
        for c_ in np.unique(p): m = np.where(p == c_)[0]; bc = np.bincount(codes[m], minlength=codes.max() + 1); hs[r_, m] = bc.argmax(); sh[r_, m] = bc.max() / len(m)
    names = pd.factorize(l)[1]; away = (hs != codes[None, :]).mean(0); fw = R.iloc[pos - H:pos][list(nodes[ix])].to_numpy(float); fr = np.nansum(fw, 0); nr = Traw.sum(0); panel = []
    for k in range(n):
        cnt = collections.Counter(hs[:, k][hs[:, k] != codes[k]]); hmode = cnt.most_common(1)[0][0] if cnt else codes[k]
        panel.append((q, nodes[ix][k], l[k], away[k], names[hmode], sh[:, k].mean(), fr[k] - fr.mean(), nr[k] - nr.mean()))
    return q, X, Y, rowsF, rowG, panel

def run(w, nw):
    R, meta = U.load(); un = [u for u in U.units(R.index) if u[0] == H]; pairs = list(range(len(un) - 1)); mine = [i for i in pairs if i * nw // len(pairs) == w]; rows, rf, rg, rp = [], [], [], []
    done = OUT / f"part_{w}_of_{nw}.pkl"; cache = {}
    if done.exists(): rows, rf, rg, rp = pickle.load(open(done, "rb"))
    have = {r["quarter_t"] for r in rows}; mine = [i for i in mine if un[i][1] not in have]
    def coefs(i):
        if i not in cache:
            q, X, Y, F, G, Pn = unit(R, meta, un, i); cf = {}
            for name, (t, feats) in MODELS.items(): cf[name] = (fit(X, feats, Y[t]), Y[t].mean())
            if "y2" in Y:
                ok = ~np.isnan(Y["y2"]); X2 = {k: v[ok] for k, v in X.items()}
                for name, feats in MODELS2.items(): cf[name] = (fit(X2, feats, Y["y2"][ok]), Y["y2"][ok].mean())
            cache[i] = (q, X, Y, F, G, Pn, cf)
            for k in [k for k in cache if k < i - 2]: del cache[k]
        return cache[i]
    for i in mine:
        q, X, Y, F, G, Pn, cf = coefs(i); row = dict(quarter_t=q, n_pairs=len(Y["y"]))
        if i >= 1:
            pc = coefs(i - 1)[6]
            for name, (t, feats) in MODELS.items(): b, ybar = pc[name]; p = pred(b, X, feats); row[name] = r2(Y[t], p, ybar); row["cs_" + name] = r2cs(Y[t], p)
        if i >= 2 and "y2" in Y:
            pc = coefs(i - 2)[6]; ok = ~np.isnan(Y["y2"]); X2 = {k: v[ok] for k, v in X.items()}; y2 = Y["y2"][ok]
            if "2G" in pc:
                for name, feats in MODELS2.items(): b, ybar = pc[name]; p = pred(b, X2, feats); row[name] = r2(y2, p, ybar); row["cs_" + name] = r2cs(y2, p)
        rows.append(row); rf += F; rg.append(G); rp += Pn; print(w, q, flush=True); pickle.dump((rows, rf, rg, rp), open(done, "wb"))

def fm(x): x = pd.Series(x).dropna(); return x.mean(), nw_t(x.to_numpy(), 4), (x > 0).mean(), len(x)

def summary():
    rows, rf, rg, rp = [], [], [], []
    for f in sorted(OUT.glob("part_*.pkl")): a, b, c, e = pickle.load(open(f, "rb")); rows += a; rf += b; rg += c; rp += e
    d = pd.DataFrame(rows).sort_values("quarter_t").reset_index(drop=True); d.to_csv(OUT / "models_quarterly.csv", index=False); print("quarters", len(d)); m = d.drop(columns=["quarter_t", "n_pairs"]).mean()
    print(pd.DataFrame({"R2": m[[c for c in m.index if not c.startswith("cs_")]], "R2_cross_section": m[[c for c in m.index if c.startswith("cs_")]].rename(lambda s: s[3:])}).round(4).to_string())
    def inc(a, b, step=2, pre=""):
        x = (d[pre + a] - d[pre + b]).dropna(); s = x.iloc[::-1].iloc[::step]; return dict(increment=f"{pre}{a} - {b}", mean=x.mean(), t_nw4=nw_t(x.to_numpy(), 4), nonoverlap_n=len(s), t_nonoverlap=s.mean() / (s.std(ddof=1) / np.sqrt(len(s))), share_pos=(x > 0).mean())
    prs = [("GC", "G"), ("GLC", "GL"), ("GB", "G"), ("GBC", "GB"), ("GBLC", "GBL"), ("GBL3C", "GBL3"), ("GSBL3C", "GSBL3"), ("GSBL3CE", "GSBL3C"), ("GBCperm", "GB"), ("GBLCperm", "GBL"), ("GBCnull", "GB"), ("rGC", "rG"), ("rGLC", "rGL"), ("rGBLC", "rGBL"), ("sGC", "sG"), ("sGBLC", "sGBL")]
    I = pd.DataFrame([inc(a, b) for a, b in prs] + [inc(a, b, 4) for a, b in [("2GC", "2G"), ("2GBLC", "2GBL"), ("2GBL3C", "2GBL3")]] + [inc(a, b, pre="cs_") for a, b in [("GBLC", "GBL"), ("GBL3C", "GBL3"), ("rGC", "rG"), ("rGLC", "rGL"), ("rGBLC", "rGBL")]]); I.to_csv(OUT / "increments.csv", index=False); print(I.round(4).to_string(index=False))
    F = pd.DataFrame(rf); Fq = F.pivot_table(index=["quarter", "lag_decile", "block_quintile"], columns="c", values=["y", "n"]).dropna(); Fq["gap"] = Fq[("y", 1)] - Fq[("y", 0)]; Fq["w"] = np.minimum(Fq[("n", 1)], Fq[("n", 0)])
    gq = Fq.groupby("quarter").apply(lambda x: np.average(x.gap, weights=x.w)); print("same-sector pairs, equal past correlation AND equal sector tightness: same-community minus different-community next-quarter correlation: mean %.4f t_nw4 %.1f share>0 %.2f" % (gq.mean(), nw_t(gq.to_numpy(), 4), (gq > 0).mean()))
    print(Fq.groupby("lag_decile").apply(lambda x: np.average(x.gap, weights=x.w)).round(3).to_string()); Fq.reset_index().to_csv(OUT / "matched_cells.csv", index=False)
    G = pd.DataFrame(rg).sort_values("quarter"); G.to_csv(OUT / "stock_level.csv", index=False); print(G.mean(numeric_only=True).round(3).to_string())
    for a, b in [("all_own_community", "all_own_sector"), ("away_own_community", "away_own_sector"), ("away_host_sector", "away_own_sector"), ("home_own_community", "home_own_sector")]: print(a, "minus", b, "mean %.4f t_nw4 %.1f share>0 %.2f n %d" % fm(G[a] - G[b]))
    P = pd.DataFrame(rp, columns=["quarter", "node", "sector", "away", "host", "host_share", "form_ex", "next_ex"]); qs = sorted(P.quarter.unique()); P["qi"] = P.quarter.map({q: i for i, q in enumerate(qs)}); P.to_csv(OUT / "exit_panel.csv", index=False)
    prev = P[["node", "qi", "sector", "away"]].copy(); prev["qi"] += 2; M = P.merge(prev, on=["node", "qi"], suffixes=("", "_prev")); M = M[M.sector == M.sector_prev]
    M["grp"] = np.select([(M.away_prev <= 0.2) & (M.away >= 0.8), (M.away_prev <= 0.2) & (M.away <= 0.2), (M.away_prev >= 0.8) & (M.away <= 0.2), (M.away_prev >= 0.8) & (M.away >= 0.8)], ["exit", "stay_home", "return", "stay_away"], "other"); print(M.grp.value_counts().to_string())
    M["form_abs"] = M.form_ex.abs(); M["next_abs"] = M.next_ex.abs(); M["form_up20"] = M.form_ex > 0.2; M["form_dn20"] = M.form_ex < -0.2; print(M.groupby("grp")[["form_ex", "form_abs", "form_up20", "form_dn20", "next_ex", "next_abs", "host_share"]].mean().round(4).to_string())
    Q = M.groupby(["quarter", "grp"])[["form_ex", "form_abs", "next_ex", "next_abs"]].mean().unstack("grp")
    for v in ["form_ex", "form_abs", "next_ex", "next_abs"]:
        for a, b in [("exit", "stay_home"), ("return", "stay_away"), ("stay_away", "stay_home")]: print(v, a, "minus", b, "mean %.4f t_nw4 %.1f share>0 %.2f quarters %d" % fm(Q[(v, a)] - Q[(v, b)]))
    E = M[M.grp == "exit"]; D = E.groupby(["sector", "host"]).agg(n=("node", "size"), stocks=("node", "nunique"), form_ex=("form_ex", "mean"), form_t=("form_ex", lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan), next_ex=("next_ex", "mean"), next_t=("next_ex", lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan)).reset_index().sort_values("n", ascending=False)
    D.to_csv(OUT / "exit_directions.csv", index=False); print("directions with exits:", len(D), "with n>=30:", int((D.n >= 30).sum()), "|t|>2 on next_ex among n>=30:", int(((D.n >= 30) & (D.next_t.abs() > 2)).sum())); print(D.head(15).round(3).to_string(index=False))

if __name__ == "__main__":
    if sys.argv[1] == "summary": summary()
    else: run(int(sys.argv[2]), int(sys.argv[3]))
