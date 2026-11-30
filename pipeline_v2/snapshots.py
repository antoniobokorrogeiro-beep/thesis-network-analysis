"""Stage B2: small tables that let figures be drawn from data/processed/v2/tables alone.
(i) snapshot_nodes / snapshot_edges: the two illustration quarters (126-day), with each stock's market beta, residual volatility,
    loadings on the first two residual modes, point-in-time sector, best-seed communities and a force-layout position.
(ii) sector_beta: mean in-window market beta of each current-GICS sector, every 126-day quarter.
Usage: python -m pipeline_v2.snapshots"""
import numpy as np, pandas as pd, networkx as nx
from . import config as C, universe as U
from .metrics import load_unit
from .networks import window, market_residuals

SNAP = ("2017Q4", "2020Q1")

def betas(X):
    m = X.mean(axis=1); mc = m - m.mean(); Xc = X - X.mean(axis=0); return Xc.T @ mc / (mc @ mc)

def run():
    R, meta = U.load(); mk = meta[meta.kept].set_index("node"); un = {(h, q): pos for h, q, pos in U.units(R.index)}; static = U.static_labels(meta)
    nrows, erows = [], []
    for q in SNAP:
        pos = un[(C.CANONICAL, q)]; w = window(R, pos, C.CANONICAL); nodes = list(w.columns); X = w.to_numpy(float); z = load_unit(C.CANONICAL, q)
        assert nodes == list(z["nodes"]); b = betas(X); E = market_residuals(X); Cr = np.corrcoef(E.T); val, vec = np.linalg.eigh(Cr)
        d = pd.DataFrame(dict(quarter=q, node=nodes, tickers=mk.node_tickers.reindex(nodes).values, company=mk.company.reindex(nodes).values,
                              sector_pit=U.pit_labels(meta, q).reindex(nodes).values, sector_static=static.reindex(nodes).values, beta=b,
                              resid_vol=E.std(axis=0, ddof=1) * np.sqrt(252), total_vol=X.std(axis=0, ddof=1) * np.sqrt(252),
                              mode1=vec[:, -1] * np.sqrt(val[-1]), mode2=vec[:, -2] * np.sqrt(val[-2]), mode1_share=val[-1] / len(nodes), mode2_share=val[-2] / len(nodes)))
        for layer in ("pearson", "resid"):
            e = z[f"{layer}_edges"]; wt = z[f"{layer}_w"]; d[f"comm_{layer}"] = z[f"{layer}_parts"][int(np.argmax(z[f"{layer}_q"]))]
            g = nx.Graph(); g.add_nodes_from(range(len(nodes))); g.add_weighted_edges_from((int(i), int(j), float(x)) for (i, j), x in zip(e, wt))
            p = nx.spring_layout(g, seed=7, iterations=300, weight="weight", k=1.6 / np.sqrt(len(nodes))); xy = np.array([p[i] for i in range(len(nodes))])
            d[f"x_{layer}"] = xy[:, 0]; d[f"y_{layer}"] = xy[:, 1]; d[f"degree_{layer}"] = np.bincount(e.ravel(), minlength=len(nodes))
            erows.append(pd.DataFrame(dict(quarter=q, layer=layer, i=e[:, 0], j=e[:, 1], w=wt)))
        nrows.append(d); print(q, len(nodes), flush=True)
    pd.concat(nrows).to_csv(C.TAB / "snapshot_nodes.csv", index=False); pd.concat(erows).to_csv(C.TAB / "snapshot_edges.csv", index=False)
    rows = []
    for (h, q), pos in un.items():
        if h != C.CANONICAL: continue
        w = window(R, pos, h); b = pd.Series(betas(w.to_numpy(float)), index=w.columns); rv = pd.Series(market_residuals(w.to_numpy(float)).std(axis=0, ddof=1) * np.sqrt(252), index=w.columns)
        lab = static.reindex(w.columns)
        for s, ix in lab.groupby(lab).groups.items(): rows.append(dict(horizon=h, quarter=q, sector=s, n=len(ix), mean_beta=b[ix].mean(), median_beta=b[ix].median(), mean_resid_vol=rv[ix].mean()))
    pd.DataFrame(rows).to_csv(C.TAB / "sector_beta.csv", index=False)

if __name__ == "__main__":
    run()
