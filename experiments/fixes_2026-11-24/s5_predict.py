"""Fix A5: out-of-sample forecast (pipeline_v2/predict.py logic) with 2023-aware labels; scheme 'pit' reproduces the locked run."""
from common import *
h = int(sys.argv[1]); scheme = sys.argv[2]
MODELS = {"G": ["g"], "C": ["c"], "GC": ["g", "c"], "L": ["lag"], "GL": ["g", "lag"], "GCL": ["g", "c", "lag"]}
def market_residuals(X):
    m = X.mean(axis=1); mc = m - m.mean(); Xc = X - X.mean(axis=0); beta = Xc.T @ mc / (mc @ mc); return Xc - np.outer(mc, beta)
def ols(Xd, y): A = np.column_stack([np.ones(len(y))] + [Xd[k] for k in Xd]); return np.linalg.lstsq(A, y, rcond=None)[0]
R, meta = U.load(); un = [u for u in U.units(R.index) if u[0] == h]; rows = []; prev = {}; labf = pit_labels_2023 if scheme == "pit2023" else U.pit_labels
for (_, q, pos), (_, q1, pos1) in zip(un[:-1], un[1:]):
    z = load_unit(h, q); nodes = z["nodes"]; lab = labf(meta, q).reindex(nodes)
    tgt = R.iloc[pos:pos1][list(nodes)]; keep = (tgt.notna().all() & lab.notna()).to_numpy() & (tgt.var().to_numpy() > 1e-12)
    ix = np.where(keep)[0]; n = len(ix); iu = np.triu_indices(n, 1)
    y = np.corrcoef(market_residuals(tgt.iloc[:, ix].to_numpy(float)).T)[iu]
    lagw = R.iloc[pos - h:pos][list(nodes[ix])].to_numpy(float); lag = np.corrcoef(market_residuals(lagw).T)[iu]
    l = lab.to_numpy(object)[ix]; g = (l[:, None] == l[None, :])[iu].astype(float)
    for layer in ("pearson", "resid", "partial"):
        P = z[f"{layer}_parts"][:, ix]; co = np.zeros((n, n))
        for p in P: co += p[:, None] == p[None, :]
        c = (co / len(P))[iu]; X = {"g": g, "c": c, "lag": lag}; cm = c >= 0.5
        row = dict(horizon=h, layer=layer, quarter_t=q, quarter_t1=q1, n_nodes=n, n_pairs=len(y))
        for gi in (1, 0):
            for ci in (1, 0):
                m = (g == gi) & (cm == bool(ci)); row[f"y_g{gi}_c{ci}"] = y[m].mean() if m.any() else np.nan; row[f"n_g{gi}_c{ci}"] = int(m.sum())
        coefs = {}
        for name, feats in MODELS.items():
            Xd = {k: X[k] for k in feats}; b = ols(Xd, y); coefs[name] = (b, y.mean())
            if layer in prev:
                bp, ybar = prev[layer][name]; pred = bp[0] + sum(bp[i + 1] * Xd[k] for i, k in enumerate(feats)); row[f"r2_oos_{name}"] = 1 - ((y - pred) ** 2).sum() / ((y - ybar) ** 2).sum()
        prev[layer] = coefs; rows.append(row)
pd.DataFrame(rows).to_csv(OUT / f"predict_{scheme}_{h}.csv", index=False); print("done", h, scheme, flush=True)
