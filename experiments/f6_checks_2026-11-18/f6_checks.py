"""Stress tests for Finding 6 (do communities predict next-quarter co-movement beyond GICS?). 126-day windows. Nothing here is locked.
A  finer taxonomy     : add 'same current GICS sub-industry' (S) to the sector dummy
B  flexible lag       : lag, lag^2, lag^3 instead of a linear lag
C  placebo communities: communities of the shuffled-returns network; real communities with labels permuted inside each sector
D  links vs groups    : TMFG adjacency (E) as a predictor next to community co-membership
E  target definition  : raw (not market-residual) correlation; a two-quarter target
F  matched on the past: next-quarter correlation by decile of past correlation, for the four sector x community cells
G  stock level        : stocks whose community is led by another sector: next-quarter correlation with their own sector and with the host sector
Usage (repo root): python experiments/f6_checks_2026-11-18/f6_checks.py run <worker> <n_workers> | summary"""
import sys, pathlib, pickle, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pipeline_v2 import config as C, universe as U
from pipeline_v2.metrics import load_unit
from pipeline_v2.networks import market_residuals
from pipeline_v2.checks import nw_t
OUT = pathlib.Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True); H = 126

MODELS = {  # name: (target, features)
    "G": ("y", ["g"]), "GC": ("y", ["g", "c"]), "GL": ("y", ["g", "lag"]), "GLC": ("y", ["g", "lag", "c"]), "GLCp": ("y", ["g", "lag", "cp"]),
    "GS": ("y", ["g", "s"]), "GSC": ("y", ["g", "s", "c"]), "GSL": ("y", ["g", "s", "lag"]), "GSLC": ("y", ["g", "s", "lag", "c"]),
    "GL3": ("y", ["g", "lag", "lag2", "lag3"]), "GL3C": ("y", ["g", "lag", "lag2", "lag3", "c"]), "GSL3": ("y", ["g", "s", "lag", "lag2", "lag3"]), "GSL3C": ("y", ["g", "s", "lag", "lag2", "lag3", "c"]),
    "GCnull": ("y", ["g", "cnull"]), "GLCnull": ("y", ["g", "lag", "cnull"]), "GCperm": ("y", ["g", "cperm"]), "GLCperm": ("y", ["g", "lag", "cperm"]),
    "GLE": ("y", ["g", "lag", "e"]), "GLEC": ("y", ["g", "lag", "e", "c"]),
    "rG": ("yraw", ["g"]), "rGC": ("yraw", ["g", "cp"]), "rGL": ("yraw", ["g", "lagraw"]), "rGLC": ("yraw", ["g", "lagraw", "cp"]),
}
MODELS2 = {"2G": ["g"], "2GC": ["g", "c"], "2GL": ["g", "lag"], "2GLC": ["g", "lag", "c"]}   # target = residual correlation over the next two quarters

def fit(X, feats, y): A = np.column_stack([np.ones(len(y))] + [X[k] for k in feats]); return np.linalg.lstsq(A, y, rcond=None)[0]
def pred(b, X, feats): return b[0] + sum(b[i + 1] * X[k] for i, k in enumerate(feats))
def comember(P):
    co = np.zeros((P.shape[1], P.shape[1]))
    for p in P: co += p[:, None] == p[None, :]
    return co / len(P)

def unit(R, meta, un, i):
    """Everything for the pair (quarter i -> quarter i+1); returns features, targets and the stock-level block."""
    (_, q, pos), (_, q1, pos1) = un[i], un[i + 1]; z = load_unit(H, q); nodes = z["nodes"]; lab = U.pit_labels(meta, q).reindex(nodes)
    tgt = R.iloc[pos:pos1][list(nodes)]; keep = (tgt.notna().all() & lab.notna()).to_numpy() & (tgt.var().to_numpy() > 1e-12)
    pos2 = un[i + 2][2] if i + 2 < len(un) else None
    ix = np.where(keep)[0]; n = len(ix); iu = np.triu_indices(n, 1); Yr = market_residuals(tgt.iloc[:, ix].to_numpy(float)); l = lab.to_numpy(object)[ix]
    sub = meta.set_index("node").sub_industry.reindex(nodes).to_numpy(object)[ix]; has = np.array([isinstance(v, str) for v in sub])
    lagw = R.iloc[pos - H:pos][list(nodes[ix])].to_numpy(float); lag = np.corrcoef(market_residuals(lagw).T)[iu]
    X = dict(g=(l[:, None] == l[None, :])[iu].astype(float), s=((sub[:, None] == sub[None, :]) & has[:, None] & has[None, :])[iu].astype(float), lag=lag, lag2=lag ** 2, lag3=lag ** 3, lagraw=np.corrcoef(lagw.T)[iu])
    X["c"] = comember(z["resid_parts"][:, ix])[iu]; X["cp"] = comember(z["pearson_parts"][:, ix])[iu]; X["cnull"] = comember(z["null_parts"][:, ix])[iu]
    rng = np.random.RandomState(zlib_seed(q)); Pp = z["resid_parts"][:, ix].copy()
    for p in Pp:
        for sec in set(l): idx = np.where(l == sec)[0]; p[idx] = p[idx][rng.permutation(len(idx))]
    X["cperm"] = comember(Pp)[iu]
    A = np.zeros((len(nodes), len(nodes)), bool); e = z["resid_edges"]; A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = True; X["e"] = A[np.ix_(ix, ix)][iu].astype(float)
    Y = dict(y=np.corrcoef(Yr.T)[iu], yraw=np.corrcoef(tgt.iloc[:, ix].to_numpy(float).T)[iu])
    if pos2 is not None:
        t2 = R.iloc[pos:pos2][list(nodes[ix])]; ok2 = t2.notna().all().to_numpy() & (t2.var().to_numpy() > 1e-12)
        if ok2.all(): Y["y2"] = np.corrcoef(market_residuals(t2.to_numpy(float)).T)[iu]
        else:
            full = np.full((n, n), np.nan); j = np.where(ok2)[0]; full[np.ix_(j, j)] = np.corrcoef(market_residuals(t2.iloc[:, j].to_numpy(float)).T); Y["y2"] = full[iu]
    # F: matched on past correlation
    dec = np.digitize(lag, np.quantile(lag, np.arange(0.1, 1, 0.1))); cm = X["c"] >= 0.5; rowsF = []
    for d in range(10):
        for gi in (1, 0):
            for ci in (1, 0):
                m = (dec == d) & (X["g"] == gi) & (cm == bool(ci))
                if m.any(): rowsF.append(dict(quarter=q, decile=d, g=gi, c=ci, n=int(m.sum()), y=Y["y"][m].mean(), lag=lag[m].mean()))
    # G: stock level
    rowsG = []
    for layer in ("pearson", "resid"):
        best = z[f"{layer}_parts"][int(np.argmax(z[f"{layer}_q"]))][ix]; secs = sorted(set(l)); idx_s = {s_: np.where(l == s_)[0] for s_ in secs}; S_ = {s_: Yr[:, idx_s[s_]].sum(1) for s_ in secs}
        dom = {c_: pd.Series(l[best == c_]).value_counts().index[0] for c_ in set(best)}; own = np.empty(n); host = np.full(n, np.nan); oth = np.empty(n); mis = np.zeros(n, bool)
        def cor(a, b): return np.corrcoef(a, b)[0, 1]
        for k in range(n):
            s_ = l[k]; m_ = len(idx_s[s_]); own[k] = cor(Yr[:, k], (S_[s_] - Yr[:, k]) / (m_ - 1)) if m_ > 1 else np.nan; h_ = dom[best[k]]
            others = [cor(Yr[:, k], S_[t_] / len(idx_s[t_])) for t_ in secs if t_ not in (s_, h_)]; oth[k] = np.mean(others)
            if h_ != s_: mis[k] = True; host[k] = cor(Yr[:, k], S_[h_] / len(idx_s[h_]))
        rowsG.append(dict(quarter=q, layer=layer, n=n, n_misfit=int(mis.sum()), mis_own=np.nanmean(own[mis]), mis_host=np.nanmean(host[mis]), mis_other=np.nanmean(oth[mis]), mis_host_gt_own=np.nanmean(host[mis] > own[mis]),
                          fit_own=np.nanmean(own[~mis]), fit_other=np.nanmean(oth[~mis])))
    return q, X, Y, rowsF, rowsG

def zlib_seed(q):
    import zlib; return zlib.crc32(q.encode()) % (2 ** 31)

def run(w, nw):
    R, meta = U.load(); un = [u for u in U.units(R.index) if u[0] == H]; pairs = list(range(len(un) - 1)); mine = [i for i in pairs if i % nw == w]; rows, rf, rg = [], [], []
    done = OUT / f"part_{w}_of_{nw}.pkl"; cache = {}
    def coefs(i):   # coefficients fitted on pair i (in-sample), cached
        if i not in cache:
            q, X, Y, F, G = unit(R, meta, un, i); cf = {}
            for name, (t, feats) in MODELS.items(): cf[name] = (fit(X, feats, Y[t]), Y[t].mean())
            if "y2" in Y:
                ok = ~np.isnan(Y["y2"]); X2 = {k: v[ok] for k, v in X.items()}
                for name, feats in MODELS2.items(): cf[name] = (fit(X2, feats, Y["y2"][ok]), Y["y2"][ok].mean())
            cache[i] = (q, X, Y, F, G, cf)
            for k in [k for k in cache if k < i - 3]: del cache[k]
        return cache[i]
    for i in mine:
        q, X, Y, F, G, cf = coefs(i); rf += F; rg += G; row = dict(quarter_t=q, n_pairs=len(Y["y"]))
        if i >= 1:
            pc = coefs(i - 1)[5]; q, X, Y, F, G, cf = coefs(i)
            for name, (t, feats) in MODELS.items(): b, ybar = pc[name]; row[name] = 1 - ((Y[t] - pred(b, X, feats)) ** 2).sum() / ((Y[t] - ybar) ** 2).sum()
        if i >= 2 and "y2" in Y:
            pc = coefs(i - 2)[5]; q, X, Y, F, G, cf = coefs(i); ok = ~np.isnan(Y["y2"]); X2 = {k: v[ok] for k, v in X.items()}; y2 = Y["y2"][ok]
            if "2G" in pc:
                for name, feats in MODELS2.items(): b, ybar = pc[name]; row[name] = 1 - ((y2 - pred(b, X2, feats)) ** 2).sum() / ((y2 - ybar) ** 2).sum()
        rows.append(row); print(w, q, flush=True)
        pickle.dump((rows, rf, rg), open(done, "wb"))

def summary():
    rows, rf, rg = [], [], []
    for f in sorted(OUT.glob("part_*.pkl")): a, b, c = pickle.load(open(f, "rb")); rows += a; rf += b; rg += c
    d = pd.DataFrame(rows).sort_values("quarter_t").reset_index(drop=True); d.to_csv(OUT / "models_quarterly.csv", index=False); print("quarters", len(d))
    m = d.drop(columns=["quarter_t", "n_pairs"]).mean(); print(m.round(4).to_string())
    def inc(a, b, step=2):
        x = (d[a] - d[b]).dropna(); s = x.iloc[::-1].iloc[::step]; return dict(increment=f"{a} - {b}", mean=x.mean(), t_naive=x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), t_nw4=nw_t(x, 4), nonoverlap_n=len(s), t_nonoverlap=s.mean() / (s.std(ddof=1) / np.sqrt(len(s))), share_pos=(x > 0).mean())
    I = pd.DataFrame([inc("GC", "G"), inc("GLC", "GL"), inc("GS", "G"), inc("GSC", "GS"), inc("GSLC", "GSL"), inc("GL3", "GL"), inc("GL3C", "GL3"), inc("GSL3C", "GSL3"), inc("GCnull", "G"), inc("GLCnull", "GL"), inc("GCperm", "G"), inc("GLCperm", "GL"),
                      inc("GLE", "GL"), inc("GLEC", "GLE"), inc("GLCp", "GL"), inc("rGC", "rG"), inc("rGLC", "rGL"), inc("2GC", "2G", 4), inc("2GLC", "2GL", 4)]); I.to_csv(OUT / "increments.csv", index=False); print(I.round(4).to_string(index=False))
    F = pd.DataFrame(rf); F["w"] = F.n; t = F.groupby(["decile", "g", "c"]).apply(lambda x: pd.Series(dict(y=np.average(x.y, weights=x.n), lag=np.average(x.lag, weights=x.n), pairs_per_q=x.n.sum() / F.quarter.nunique()))).reset_index(); t.to_csv(OUT / "matched_on_lag.csv", index=False)
    print(t.pivot_table(index="decile", columns=["g", "c"], values="y").round(3).to_string()); print(t.pivot_table(index="decile", columns=["g", "c"], values="pairs_per_q").round(0).to_string())
    # within-decile gap same-sector: same community minus different community, per quarter then across quarters
    Fq = F[F.g == 1].pivot_table(index=["quarter", "decile"], columns="c", values="y").dropna(); gap = (Fq[1] - Fq[0]).groupby("quarter").mean(); print("same-sector gap at equal past correlation: mean", round(gap.mean(), 4), "t_nw4", round(nw_t(gap, 4), 1), "share>0", round((gap > 0).mean(), 2))
    G = pd.DataFrame(rg); G.to_csv(OUT / "stock_level.csv", index=False); print(G.groupby("layer").mean(numeric_only=True).round(3).to_string())
    for layer, x in G.groupby("layer"): dd = (x.mis_host - x.mis_own); print(layer, "host minus own: mean", round(dd.mean(), 4), "t_nw4", round(nw_t(dd.to_numpy(), 4), 1), "share quarters host>own", round((dd > 0).mean(), 2))

if __name__ == "__main__":
    if sys.argv[1] == "summary": summary()
    else: run(int(sys.argv[2]), int(sys.argv[3]))
