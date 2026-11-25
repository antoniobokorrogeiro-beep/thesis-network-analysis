"""Tree neighbours with the locked sector rule (current sector of each sub-industry), except the two pre-2023 sub-industries of the movers."""
from common import *
import glob
cp = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "comem_panel_2023_part*.csv")))])
R, meta0 = U.load(); meta = meta_with_old_subs(meta0); k = meta[meta.kept]
sec_of = k.groupby("sub_industry").sector_static.agg(lambda s: s.mode().iat[0])
sec_of[DPOS] = IT; sec_of["General Merchandise Stores"] = CD
old = pd.read_csv(C.TAB / "subind_comembership.csv")
for l in ("pearson", "resid"):
    x = cp[cp.layer == l].groupby(["a", "b"]).agg(comembership=("comembership", "mean"), quarters=("quarter", "size")).reset_index()
    d = x[x.a == x.b].set_index("a"); keep = list(d.index[d.quarters >= 40]); M = pd.DataFrame(0.0, index=keep, columns=keep)
    for r in x[x.a.isin(keep) & x.b.isin(keep)].itertuples(): M.at[r.a, r.b] = r.comembership; M.at[r.b, r.a] = r.comembership
    b = M.to_numpy().copy(); np.fill_diagonal(b, -1); nn = [M.index[i] for i in b.argmax(1)]; sec = sec_of.reindex(keep)
    nb = pd.DataFrame(dict(sub_industry=keep, sector=sec.values, nearest=nn, nearest_sector=sec_of.reindex(nn).values, comembership=b.max(1))); nb["same"] = nb.sector == nb.nearest_sector
    per = sec.value_counts(); rnd = ((nb.sector.map(per) - 1) / (len(keep) - 1)).mean()
    print(f"\n== tree {l}: {nb.same.sum()} of {len(nb)} nearest in own sector (random {rnd:.3f})")
    nb.to_csv(OUT / f"tree_neighbours_2023_{l}.csv", index=False)
    if l == "pearson": print(nb[~nb.same].sort_values("comembership", ascending=False)[["sub_industry", "sector", "nearest", "nearest_sector", "comembership"]].round(3).to_string(index=False))
