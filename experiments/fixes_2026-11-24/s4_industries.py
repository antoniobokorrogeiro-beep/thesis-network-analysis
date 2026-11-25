"""Fix A4: cross-sector stocks, stock-level next-quarter test, sub-industry cohesion and co-membership with 2023-aware sectors
and pre-2023 sub-industries for the 2023 movers. Logic from pipeline_v2/industries.py and f6_round2.py (stock level)."""
from common import *
import collections
part, nparts = int(sys.argv[1]), int(sys.argv[2])
R, meta0 = U.load(); meta = meta_with_old_subs(meta0); mk = meta[meta.kept].set_index("node")
un = [u for u in U.units(R.index) if u[0] == 126]
def market_residuals(X):
    m = X.mean(axis=1); mc = m - m.mean(); Xc = X - X.mean(axis=0); beta = Xc.T @ mc / (mc @ mc); return Xc - np.outer(mc, beta)
def cor(a, b): return np.corrcoef(a, b)[0, 1]
coh, mis_rows, comem, subsec, stock = [], [], [], [], []
for i, (_, q, pos) in enumerate(un):
    if i % nparts != part: continue
    z = load_unit(126, q); nodes = list(z["nodes"]); n = len(nodes)
    sec = pit_labels_2023(meta0, q).reindex(nodes).to_numpy(object); sub = mk.sub_industry.reindex(nodes).to_numpy(object)
    scodes, sidx = np.unique(sec.astype(str), return_inverse=True); cnt = pd.Series(sub).value_counts(); groups = list(cnt.index[cnt >= 3])
    G = np.column_stack([(sub == g).astype(float) for g in groups]); ng = G.sum(0)
    for g in groups:
        for s_, c_ in pd.Series(sec[sub == g]).value_counts().items(): subsec.append(dict(quarter=q, sub_industry=g, sector=s_, n=int(c_)))
    for layer in ("pearson", "resid"):
        e, parts, qual = z[f"{layer}_edges"], z[f"{layer}_parts"], z[f"{layer}_q"]; best = parts[int(np.argmax(qual))]; deg = np.bincount(e.ravel(), minlength=n).astype(float); m2 = deg.sum()
        a, b = sub[e[:, 0]], sub[e[:, 1]]
        for g in cnt.index[cnt >= 4]:
            mask = sub == g; vol = deg[mask].sum(); ies = 2 * ((a == g) & (b == g)).sum() / vol; top = pd.Series(best[mask]).value_counts().iat[0] / mask.sum()
            coh.append(dict(quarter=q, layer=layer, sub_industry=g, n=int(mask.sum()), ies=ies, ies_lift=ies / (vol / m2), top_share=top))
        S = np.zeros((len(groups), len(groups))); misfit = np.zeros(n)
        for p in parts:
            M = np.zeros((n, p.max() + 1)); M[np.arange(n), p] = 1; GM = G.T @ M; S += GM @ GM.T
            ct = np.zeros((p.max() + 1, len(scodes))); np.add.at(ct, (p, sidx), 1); misfit += ct.argmax(1)[p] != sidx
        S /= len(parts); den = np.outer(ng, ng); np.fill_diagonal(den, ng * (ng - 1)); S = (S - np.diag(ng)) / den
        for i1, gi in enumerate(groups):
            for j in range(i1, len(groups)): comem.append(dict(layer=layer, quarter=q, a=gi, b=groups[j], comembership=S[i1, j]))
        ctb = pd.crosstab(best, sec.astype(str)); host = ctb.idxmax(axis=1)
        for k, nd in enumerate(nodes): mis_rows.append(dict(layer=layer, quarter=q, node=nd, sector_pit=sec[k], misfit=misfit[k] / len(parts), host=host[best[k]], away=host[best[k]] != sec[k]))
    # stock level (resid communities, as in f6_round2), target = next quarter
    if i + 1 < len(un):
        pos1 = un[i + 1][2]; lab = pd.Series(sec, index=nodes); tgt = R.iloc[pos:pos1][nodes]
        keep = (tgt.notna().all() & lab.notna()).to_numpy() & (tgt.var().to_numpy() > 1e-12); ix = np.where(keep)[0]; nn = len(ix)
        Yr = market_residuals(tgt.iloc[:, ix].to_numpy(float)); codes = pd.factorize(sec[ix])[0]; P = z["resid_parts"][:, ix]; best = P[int(np.argmax(z["resid_q"]))]
        idx_s = {s_: np.where(codes == s_)[0] for s_ in range(codes.max() + 1)}; S_ = {s_: Yr[:, v].sum(1) for s_, v in idx_s.items()}
        idx_c = {c_: np.where(best == c_)[0] for c_ in set(best)}; C_ = {c_: Yr[:, v].sum(1) for c_, v in idx_c.items()}; dom = {c_: np.bincount(codes[v]).argmax() for c_, v in idx_c.items()}
        own = np.full(nn, np.nan); com = np.full(nn, np.nan); hst = np.full(nn, np.nan); away = np.zeros(nn, bool)
        for k in range(nn):
            s_, c_ = codes[k], best[k]; ms, mc = len(idx_s[s_]), len(idx_c[c_])
            if ms > 1: own[k] = cor(Yr[:, k], (S_[s_] - Yr[:, k]) / (ms - 1))
            if mc > 1: com[k] = cor(Yr[:, k], (C_[c_] - Yr[:, k]) / (mc - 1))
            if dom[c_] != s_: away[k] = True; hst[k] = cor(Yr[:, k], S_[dom[c_]] / len(idx_s[dom[c_]]))
        ok = ~np.isnan(own) & ~np.isnan(com)
        stock.append(dict(quarter=q, n=nn, n_away=int(away.sum()), all_own_sector=own[ok].mean(), all_own_community=com[ok].mean(), away_own_sector=own[ok & away].mean(),
                          away_own_community=com[ok & away].mean(), away_host_sector=np.nanmean(hst[away]), home_own_sector=own[ok & ~away].mean(), home_own_community=com[ok & ~away].mean()))
for name, rows in (("subind_cohesion", coh), ("misfit_panel", mis_rows), ("comem_panel", comem), ("subsec_panel", subsec), ("stock_level", stock)):
    pd.DataFrame(rows).to_csv(OUT / f"{name}_2023_part{part}.csv", index=False)
print("done", part, flush=True)
