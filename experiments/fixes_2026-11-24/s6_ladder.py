"""Fix A6: Table 4.4 benchmark ladder and placebos (f6_round2.py logic, numpy only), 126-day, resid communities.
Workers take contiguous chunks; each chunk starts one quarter early so every target has last quarter's coefficients."""
from common import *
import zlib
scheme, w, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); H = 126
L3 = ["lag", "lag2", "lag3"]
LADDER = [("G", ["g"]), ("GS", ["g", "s"]), ("GB", ["g", "bm"]), ("GL", ["g", "lag"]), ("GBL", ["g", "bm", "lag"]), ("GBL3", ["g", "bm"] + L3), ("GSBL3", ["g", "s", "bm"] + L3)]
MODELS = {}
for nm, f in LADDER: MODELS[nm] = ("y", f); MODELS[nm + "C"] = ("y", f + ["c"])
MODELS.update({"GCperm": ("y", ["g", "cperm"]), "GBCperm": ("y", ["g", "bm", "cperm"]), "GCnull": ("y", ["g", "cnull"]), "GBCnull": ("y", ["g", "bm", "cnull"]),
               "rG": ("yraw", ["g"]), "rGC": ("yraw", ["g", "c"]), "rGL": ("yraw", ["g", "lagraw"]), "rGLC": ("yraw", ["g", "lagraw", "c"]), "rGBL": ("yraw", ["g", "bm", "lagraw"]), "rGBLC": ("yraw", ["g", "bm", "lagraw", "c"])})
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
R, meta = U.load(); metao = meta_with_old_subs(meta); metaf = meta_fixed(meta) if USE_SUB_FIX else meta; un = [u for u in U.units(R.index) if u[0] == H]; npairs = len(un) - 1
mine = [i for i in range(npairs) if i * nw // npairs == w]; todo = ([mine[0] - 1] if mine[0] > 0 else []) + mine
labf = pit_labels_2023 if scheme == "pit2023" else U.pit_labels; rows = []; prevb = None
for i in todo:
    (_, q, pos), (_, q1, pos1) = un[i], un[i + 1]; z = load_unit(H, q); nodes = z["nodes"]; lab = labf(meta, q).reindex(nodes)
    tgt = R.iloc[pos:pos1][list(nodes)]; keep = (tgt.notna().all() & lab.notna()).to_numpy() & (tgt.var().to_numpy() > 1e-12)
    ix = np.where(keep)[0]; n = len(ix); iu = np.triu_indices(n, 1); Traw = tgt.iloc[:, ix].to_numpy(float); Yr = market_residuals(Traw); l = lab.to_numpy(object)[ix]; codes = pd.factorize(l)[0]
    mm = metao if (scheme == "pit2023" and q < FIRST_2023) else metaf
    sub = mm.set_index("node").sub_industry.reindex(nodes).to_numpy(object)[ix]; has = np.array([isinstance(v, str) for v in sub])
    lagw = R.iloc[pos - H:pos][list(nodes[ix])].to_numpy(float); Lm = np.corrcoef(market_residuals(lagw).T); lag = Lm[iu]
    X = dict(g=(l[:, None] == l[None, :])[iu].astype(float), s=((sub[:, None] == sub[None, :]) & has[:, None] & has[None, :])[iu].astype(float), lag=lag, lag2=lag ** 2, lag3=lag ** 3,
             lagraw=np.corrcoef(lagw.T)[iu], bm=block_mean(Lm, codes)[iu])
    P = z["resid_parts"][:, ix]; X["c"] = comember(P)[iu]; X["cnull"] = comember(z["null_parts"][:, ix])[iu]
    rng = np.random.RandomState(zlib.crc32(q.encode()) % (2 ** 31)); Pp = P.copy()
    for p in Pp:
        for sec in range(codes.max() + 1): idx = np.where(codes == sec)[0]; p[idx] = p[idx][rng.permutation(len(idx))]
    X["cperm"] = comember(Pp)[iu]; Y = dict(y=np.corrcoef(Yr.T)[iu], yraw=np.corrcoef(Traw.T)[iu])
    b = {nm: (fit(X, f, Y[t]), Y[t].mean()) for nm, (t, f) in MODELS.items()}
    if prevb is not None and i in mine:
        row = dict(quarter_t=q, quarter_t1=q1)
        for nm, (t, f) in MODELS.items():
            bp, ybar = prevb[nm]; yy = Y[t]; row[nm] = 1 - ((yy - pred(bp, X, f)) ** 2).sum() / ((yy - ybar) ** 2).sum()
        rows.append(row)
    prevb = b
pd.DataFrame(rows).to_csv(OUT / f"ladder_{scheme}_part{w}.csv", index=False); print("done", scheme, w, len(rows), flush=True)
