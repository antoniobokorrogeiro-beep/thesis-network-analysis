"""Stage G: industry deep dive on the stored 126-day networks (Pearson and market-residual).
subindustry_cohesion: internal edge share, lift and largest-community share of every GICS sub-industry with 4+ stocks, per quarter.
subind_comembership:  how often stocks of two sub-industries share a community (mean over 20 seeds and all quarters): a market-revealed industry tree.
stock_misfits:        stocks whose community is dominated by another sector, and which sector hosts them.
sector_position:      how central each sector is (mean hop distance of its stocks to all others / overall mean).
Sub-industries are current GICS (vendor-labelled nodes only); sectors are point-in-time.   Usage: python -m pipeline_v2.industries"""
import collections, numpy as np, pandas as pd
from . import config as C, universe as U
from .metrics import load_unit, hop_matrix

def run():
    R, meta = U.load(); mk = meta[meta.kept].set_index("node"); coh, pos = [], []; acc = {l: collections.defaultdict(lambda: [0.0, 0]) for l in ("pearson", "resid")}
    mis = {l: collections.defaultdict(lambda: [0, 0.0, collections.Counter()]) for l in ("pearson", "resid")}; subsec = {}
    for h, q, _ in U.units(R.index):
        if h != C.CANONICAL: continue
        z = load_unit(h, q); nodes = list(z["nodes"]); n = len(nodes); sec = U.pit_labels(meta, q).reindex(nodes).to_numpy(object); sub = mk.sub_industry.reindex(nodes).to_numpy(object)
        scodes, sidx = np.unique(sec, return_inverse=True); cnt = pd.Series(sub).value_counts(); groups = [g for g in cnt.index[cnt >= 3]]; G = np.column_stack([(sub == g).astype(float) for g in groups]); ng = G.sum(0)
        for g in groups: subsec[g] = pd.Series(sec[sub == g]).mode().iat[0]
        for layer in ("pearson", "resid"):
            e, parts, qual = z[f"{layer}_edges"], z[f"{layer}_parts"], z[f"{layer}_q"]; best = parts[int(np.argmax(qual))]; deg = np.bincount(e.ravel(), minlength=n).astype(float); m2 = deg.sum()
            a, b = sub[e[:, 0]], sub[e[:, 1]]
            for g in cnt.index[cnt >= 4]:
                mask = sub == g; vol = deg[mask].sum(); ies = 2 * ((a == g) & (b == g)).sum() / vol; top = pd.Series(best[mask]).value_counts().iat[0] / mask.sum()
                coh.append(dict(quarter=q, layer=layer, sub_industry=g, sector=subsec[g], n=int(mask.sum()), ies=ies, ies_lift=ies / (vol / m2), top_share=top))
            S = np.zeros((len(groups), len(groups))); misfit = np.zeros(n)
            for p in parts:
                M = np.zeros((n, p.max() + 1)); M[np.arange(n), p] = 1; GM = G.T @ M; S += GM @ GM.T
                ct = np.zeros((p.max() + 1, len(scodes))); np.add.at(ct, (p, sidx), 1); misfit += ct.argmax(1)[p] != sidx
            S /= len(parts); den = np.outer(ng, ng); np.fill_diagonal(den, ng * (ng - 1)); S = (S - np.diag(ng)) / den
            for i, gi in enumerate(groups):
                for j in range(i, len(groups)): v = acc[layer][(gi, groups[j])]; v[0] += S[i, j]; v[1] += 1
            ctb = pd.crosstab(best, sec); host = ctb.idxmax(axis=1)
            for k, nd in enumerate(nodes):
                v = mis[layer][nd]; v[0] += 1; v[1] += misfit[k] / len(parts)
                if host[best[k]] != sec[k]: v[2][host[best[k]]] += 1
            D = hop_matrix(n, e); md = D.mean(1); allm = md.mean()
            for s in scodes: pos.append(dict(quarter=q, layer=layer, sector=s, n=int((sec == s).sum()), relative_distance=md[sec == s].mean() / allm, mean_degree=deg[sec == s].mean()))
        print(q, flush=True)
    pd.DataFrame(coh).to_csv(C.TAB / "subindustry_cohesion.csv", index=False); pd.DataFrame(pos).to_csv(C.TAB / "sector_position.csv", index=False)
    pd.DataFrame([dict(layer=l, a=a, b=b, sector_a=subsec[a], sector_b=subsec[b], comembership=v[0] / v[1], quarters=v[1]) for l in acc for (a, b), v in acc[l].items()]).to_csv(C.TAB / "subind_comembership.csv", index=False)
    rows = []
    for l in mis:
        for nd, (nq, s, hosts) in mis[l].items():
            top = hosts.most_common(1); rows.append(dict(layer=l, node=nd, company=mk.at[nd, "company"], tickers=mk.at[nd, "node_tickers"], sector=mk.at[nd, "sector_static"], sub_industry=mk.at[nd, "sub_industry"], quarters=nq,
                                                         misfit_share=s / nq, host_sector=top[0][0] if top else "", host_share=top[0][1] / nq if top else 0.0))
    pd.DataFrame(rows).to_csv(C.TAB / "stock_misfits.csv", index=False)

if __name__ == "__main__":
    run()
    c = pd.read_csv(C.TAB / "subindustry_cohesion.csv"); s = c[c.layer == "resid"].groupby(["sub_industry", "sector"]).agg(quarters=("n", "size"), n=("n", "mean"), ies=("ies", "mean"), lift=("ies_lift", "mean"), top=("top_share", "mean")).reset_index()
    s = s[s.quarters >= 40].sort_values("top", ascending=False); pd.set_option("display.width", 220); print(len(s)); print(s.head(14).round(2).to_string(index=False)); print(s.tail(8).round(2).to_string(index=False))
    m = pd.read_csv(C.TAB / "stock_misfits.csv"); x = m[(m.layer == "resid") & (m.quarters >= 40)].sort_values("host_share", ascending=False); print(x.head(22)[["company", "tickers", "sector", "sub_industry", "quarters", "misfit_share", "host_sector", "host_share"]].round(2).to_string(index=False))
    p = pd.read_csv(C.TAB / "sector_position.csv"); print(p.groupby(["layer", "sector"]).relative_distance.mean().unstack(0).round(3).to_string())
