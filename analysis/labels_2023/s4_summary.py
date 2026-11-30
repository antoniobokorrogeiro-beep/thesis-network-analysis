from common import *
import glob
def cat(name): return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / f"{name}_2023_part*.csv")))])
R, meta = U.load(); mk = meta[meta.kept].set_index("node"); pd.set_option("display.width", 250)
mp = cat("misfit_panel")
rows = []
for (l, nd), g in mp.groupby(["layer", "node"]):
    aw = g[g.away]; hm = aw.host.mode().iat[0] if len(aw) else ""; hs = (aw.host == hm).sum() / len(g) if len(aw) else 0.0
    rows.append(dict(layer=l, node=nd, company=mk.at[nd, "company"], sector_now=mk.at[nd, "sector_static"], quarters=len(g), misfit_share=g.misfit.mean(), host_sector=hm, host_share=hs,
                     mover_2023=nd in MOVERS_2023))
m = pd.DataFrame(rows); m.to_csv(OUT / "stock_misfits_2023.csv", index=False)
old = pd.read_csv(C.TAB / "stock_misfits.csv")
for l in ("pearson", "resid"):
    x = m[(m.layer == l) & (m.quarters >= 40)].sort_values("host_share", ascending=False); o = old[(old.layer == l) & (old.quarters >= 40)].sort_values("host_share", ascending=False)
    print(f"\n== {l}: stocks 40+ quarters:", len(x), "| host share >=0.40: new", (x.host_share >= 0.4).sum(), "old", (o.host_share >= 0.4).sum(), "| >=0.50: new", (x.host_share >= 0.5).sum(), "old", (o.host_share >= 0.5).sum())
    print(x[x.host_share >= 0.4][["company", "sector_now", "quarters", "misfit_share", "host_sector", "host_share", "mover_2023"]].round(2).to_string(index=False))
    gone = set(o[o.host_share >= 0.4].node) - set(x[x.host_share >= 0.4].node); print("dropped out under dated labels:", ", ".join(mk.loc[list(gone), "company"]))
s = cat("stock_level").sort_values("quarter"); s.to_csv(OUT / "stock_level_2023.csv", index=False)
print("\n== stock level (resid communities, next quarter):"); print(s.mean(numeric_only=True).round(3).to_string())
for a, b in [("away_own_community", "away_own_sector"), ("away_host_sector", "away_own_sector"), ("home_own_community", "home_own_sector"), ("all_own_community", "all_own_sector")]:
    d = (s[a] - s[b]).dropna(); print(a, "-", b, "mean %.4f t_nw4 %.1f" % (d.mean(), nw_t(d.values)))
# sub-industry cohesion
c = cat("subind_cohesion"); ss = cat("subsec_panel"); sec_of = ss.groupby(["sub_industry", "sector"]).n.sum().reset_index().sort_values("n").groupby("sub_industry").tail(1).set_index("sub_industry").sector
t = c[c.layer == "pearson"].groupby("sub_industry").agg(quarters=("n", "size"), n=("n", "mean"), top=("top_share", "mean"), ies=("ies", "mean")).reset_index(); t["sector"] = t.sub_industry.map(sec_of)
t = t[t.quarters >= 40].sort_values("top", ascending=False); t.to_csv(OUT / "subindustry_cohesion_2023_summary.csv", index=False)
print("\n== sub-industries 4+ stocks in 40+ quarters:", len(t), "| top share >=0.90:", (t.top >= 0.9).sum())
print(t[t.sub_industry.isin(["General Merchandise Stores", DPOS, "Consumer Staples Merchandise Retail", "Transaction & Payment Processing Services", "Human Resource & Employment Services"])].round(3).to_string(index=False))
# co-membership tree neighbours
cp = cat("comem_panel"); out = []
for l in ("pearson", "resid"):
    x = cp[cp.layer == l].groupby(["a", "b"]).agg(comembership=("comembership", "mean"), quarters=("quarter", "size")).reset_index()
    d = x[x.a == x.b].set_index("a"); keep = list(d.index[d.quarters >= 40]); M = pd.DataFrame(0.0, index=keep, columns=keep)
    for r in x[x.a.isin(keep) & x.b.isin(keep)].itertuples(): M.at[r.a, r.b] = r.comembership; M.at[r.b, r.a] = r.comembership
    b = M.to_numpy().copy(); np.fill_diagonal(b, -1); nn = [M.index[i] for i in b.argmax(1)]; sec = sec_of.reindex(keep)
    nb = pd.DataFrame(dict(layer=l, sub_industry=keep, sector=sec.values, nearest=nn, nearest_sector=sec_of.reindex(nn).values, comembership=b.max(1)))
    nb["same_sector"] = nb.sector == nb.nearest_sector; per = sec.value_counts(); rnd = ((nb.sector.map(per) - 1) / (len(keep) - 1)).mean()
    out.append(nb); print(f"\n== tree {l}: {nb.same_sector.sum()} of {len(nb)} nearest in own sector (random {rnd:.3f})")
    if l == "pearson": print(nb[~nb.same_sector].sort_values("comembership", ascending=False)[["sub_industry", "sector", "nearest", "nearest_sector", "comembership"]].round(3).to_string(index=False))
pd.concat(out).to_csv(OUT / "tree_neighbours_2023.csv", index=False)
x = cp.groupby(["layer", "a", "b"]).agg(comembership=("comembership", "mean"), quarters=("quarter", "size")).reset_index(); x["sector_a"] = x.a.map(sec_of); x["sector_b"] = x.b.map(sec_of); x.to_csv(OUT / "subind_comembership_2023.csv", index=False)
