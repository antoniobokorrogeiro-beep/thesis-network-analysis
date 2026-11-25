"""R6 (supervisor point 1): the forecast ladder on strict point-in-time members (networks/strict from r1). Same code as
experiments/fixes_2026-11-24/s6_ladder.py: coefficients fitted by OLS on all pairs of quarter t-1 (predictors from the
window ending at t-1, target = market-residual correlation over the days of quarter t only), then applied to the pairs
of quarter t; out-of-sample R2 = 1 - SSE / sum of squares around the previous quarter's target mean. Usage: <worker> <n>"""
from rcommon import *
w, nw = int(sys.argv[1]), int(sys.argv[2]); H = 126
sys.path.insert(0, str(HERE.parent / "fixes_2026-11-24"))
L3 = ["lag", "lag2", "lag3"]
LADDER = [("G", ["g"]), ("GS", ["g", "s"]), ("GB", ["g", "bm"]), ("GL", ["g", "lag"]), ("GBL3", ["g", "bm"] + L3), ("GSBL3", ["g", "s", "bm"] + L3)]
MODELS = {}
for nm, f in LADDER: MODELS[nm] = f; MODELS[nm + "C"] = f + ["c"]
def market_residuals(X):
    m = X.mean(axis=1); mc = m - m.mean(); Xc = X - X.mean(axis=0); beta = Xc.T @ mc / (mc @ mc); return Xc - np.outer(mc, beta)
def fit(X, feats, y): A = np.column_stack([np.ones(len(y))] + [X[k] for k in feats]); return np.linalg.lstsq(A, y, rcond=None)[0]
def pred(b, X, feats): return b[0] + sum(b[i + 1] * X[k] for i, k in enumerate(feats))
def comember(P):
    co = np.zeros((P.shape[1], P.shape[1]))
    for p in P: co += p[:, None] == p[None, :]
    return co / len(P)
def block_mean(M, codes):
    n = len(codes); k = codes.max() + 1; Z = np.zeros((n, k)); Z[np.arange(n), codes] = 1; M0 = M.copy(); np.fill_diagonal(M0, 0); S = Z.T @ M0 @ Z; sz = Z.sum(0); cnt = np.outer(sz, sz) - np.diag(sz)
    B = np.where(cnt > 0, S / np.maximum(cnt, 1), np.trace(S) / max(np.trace(cnt), 1)); return B[codes][:, codes]
R, meta = U.load(); metao = meta_with_old_subs(meta); metaf = meta_fixed(meta); un = [u for u in U.units(R.index) if u[0] == H]; npairs = len(un) - 1
mine = [i for i in range(npairs) if i * nw // npairs == w]; todo = ([mine[0] - 1] if mine[0] > 0 else []) + mine; rows = []; prevb = None
for i in todo:
    (_, q, pos), (_, q1, pos1) = un[i], un[i + 1]; zz = np.load(NETS / "strict" / f"{q}.npz"); nodes = zz["nodes"]; lab = pit_labels_2023(meta, q).reindex(nodes)
    tgt = R.iloc[pos:pos1][list(nodes)]; keep = (tgt.notna().all() & lab.notna()).to_numpy() & (tgt.var().to_numpy() > 1e-12)
    ix = np.where(keep)[0]; n = len(ix); iu = np.triu_indices(n, 1); Yr = market_residuals(tgt.iloc[:, ix].to_numpy(float)); l = lab.to_numpy(object)[ix]; codes = pd.factorize(l)[0]
    mm = metao if q < FIRST_2023 else metaf; sub = mm.set_index("node").sub_industry.reindex(nodes).to_numpy(object)[ix]; has = np.array([isinstance(v, str) for v in sub])
    lagw = R.iloc[pos - H:pos][list(nodes[ix])].to_numpy(float); Lm = np.corrcoef(market_residuals(lagw).T); lag = Lm[iu]
    X = dict(g=(l[:, None] == l[None, :])[iu].astype(float), s=((sub[:, None] == sub[None, :]) & has[:, None] & has[None, :])[iu].astype(float), lag=lag, lag2=lag ** 2, lag3=lag ** 3,
             bm=block_mean(Lm, codes)[iu], c=comember(zz["resid_parts"][:, ix])[iu])
    y = np.corrcoef(Yr.T)[iu]; b = {nm: (fit(X, f, y), y.mean()) for nm, f in MODELS.items()}
    if prevb is not None and i in mine:
        row = dict(quarter_t=q, quarter_t1=q1, pairs=len(y))
        for nm, f in MODELS.items(): bp, ybar = prevb[nm]; row[nm] = 1 - ((y - pred(bp, X, f)) ** 2).sum() / ((y - ybar) ** 2).sum()
        rows.append(row)
    prevb = b
pd.DataFrame(rows).to_csv(OUT / f"strict_ladder_part{w}.csv", index=False); print("done", w, len(rows), flush=True)
