"""Out-of-sample test: do quarter-t Leiden communities predict quarter-(t+1) market-residual correlation beyond GICS?
Target: residual correlation on the trading days strictly after the quarter-t end, up to the quarter-(t+1) end (no overlap with any quarter-t window).
Coefficients are estimated on (t-1 -> t) and applied to (t -> t+1).  Usage: python -m pipeline_v2.predict <horizon> | merge"""
import sys, numpy as np, pandas as pd
from . import config as C, universe as U
from .metrics import load_unit
from .networks import market_residuals

MODELS = {"G": ["g"], "C": ["c"], "GC": ["g", "c"], "L": ["lag"], "GL": ["g", "lag"], "GCL": ["g", "c", "lag"]}

def ols(Xd, y):
    A = np.column_stack([np.ones(len(y))] + [Xd[k] for k in Xd]); return np.linalg.lstsq(A, y, rcond=None)[0]

def run(h):
    R, meta = U.load(); un = [u for u in U.units(R.index) if u[0] == h]; rows = []; prev = {}
    for (_, q, pos), (_, q1, pos1) in zip(un[:-1], un[1:]):
        z = load_unit(h, q); nodes = z["nodes"]; lab = U.pit_labels(meta, q).reindex(nodes)
        tgt = R.iloc[pos:pos1][list(nodes)]; keep = (tgt.notna().all() & lab.notna()).to_numpy() & (tgt.var().to_numpy() > 1e-12)
        ix = np.where(keep)[0]; n = len(ix); iu = np.triu_indices(n, 1)
        y = np.corrcoef(market_residuals(tgt.iloc[:, ix].to_numpy(float)).T)[iu]
        lagw = R.iloc[pos - h:pos][list(nodes[ix])].to_numpy(float); lag = np.corrcoef(market_residuals(lagw).T)[iu]
        l = lab.to_numpy(object)[ix]; g = (l[:, None] == l[None, :])[iu].astype(float)
        for layer in ("pearson", "resid", "partial"):
            P = z[f"{layer}_parts"][:, ix]; co = np.zeros((n, n))
            for p in P: co += p[:, None] == p[None, :]
            c = (co / len(P))[iu]; X = {"g": g, "c": c, "lag": lag}; cm = c >= 0.5; row = dict(horizon=h, layer=layer, quarter_t=q, quarter_t1=q1, n_nodes=n, n_pairs=len(y), target_days=pos1 - pos,
                       corr_y_g=np.corrcoef(y, g)[0, 1], corr_y_c=np.corrcoef(y, c)[0, 1], corr_y_lag=np.corrcoef(y, lag)[0, 1], share_same_sector=g.mean(), share_comember=cm.mean())
            for gi in (1, 0):
                for ci in (1, 0):
                    m = (g == gi) & (cm == bool(ci)); row[f"y_g{gi}_c{ci}"] = y[m].mean() if m.any() else np.nan; row[f"n_g{gi}_c{ci}"] = int(m.sum())
            coefs = {}
            for name, feats in MODELS.items():
                Xd = {k: X[k] for k in feats}; b = ols(Xd, y); coefs[name] = (b, y.mean())
                fit = b[0] + sum(b[i + 1] * Xd[k] for i, k in enumerate(feats)); row[f"r2_is_{name}"] = 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()
                if layer in prev:
                    bp, ybar = prev[layer][name]; pred = bp[0] + sum(bp[i + 1] * Xd[k] for i, k in enumerate(feats))
                    row[f"r2_oos_{name}"] = 1 - ((y - pred) ** 2).sum() / ((y - ybar) ** 2).sum()
            prev[layer] = coefs; rows.append(row)
        print(h, q, n, flush=True)
    pd.DataFrame(rows).to_csv(C.TAB / f"predict_quarterly_{h}.csv", index=False)

if __name__ == "__main__":
    if sys.argv[1] == "merge": pd.concat([pd.read_csv(C.TAB / f"predict_quarterly_{h}.csv") for h in C.HORIZONS]).to_csv(C.TAB / "predict_quarterly.csv", index=False)
    else: run(int(sys.argv[1]))
