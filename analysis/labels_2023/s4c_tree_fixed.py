"""Tree neighbours with pair order canonicalised. pipeline_v2/industries.py stores a pair as (a,b) or (b,a) depending on the
quarter's group order, and tree.py keeps only one of the two partial averages. Here both are merged (quarter-weighted)."""
from common import *
import glob
def canon(x):
    x = x.copy(); sw = x.a > x.b; x.loc[sw, ["a", "b"]] = x.loc[sw, ["b", "a"]].values; return x
def neighbours(pairs, sec_of, label):
    d = pairs[pairs.a == pairs.b].set_index("a"); keep = list(d.index[d.quarters >= 40]); M = pd.DataFrame(0.0, index=keep, columns=keep)
    for r in pairs[pairs.a.isin(keep) & pairs.b.isin(keep)].itertuples(): M.at[r.a, r.b] = r.comembership; M.at[r.b, r.a] = r.comembership
    b = M.to_numpy().copy(); np.fill_diagonal(b, -1); nn = [M.index[i] for i in b.argmax(1)]; sec = sec_of.reindex(keep)
    nb = pd.DataFrame(dict(sub_industry=keep, sector=sec.values, nearest=nn, nearest_sector=sec_of.reindex(nn).values, comembership=b.max(1), within=np.diag(M.to_numpy()))); nb["same"] = nb.sector == nb.nearest_sector
    per = sec.value_counts(); rnd = ((nb.sector.map(per) - 1) / (len(keep) - 1)).mean()
    print(f"{label}: {nb.same.sum()} of {len(nb)} nearest in own sector (random {rnd:.3f})"); return nb, M
R, meta0 = U.load(); res = {}
# (1) locked table, pairs merged
old = pd.read_csv(C.TAB / "subind_comembership.csv"); sec_old = pd.concat([old[["a", "sector_a"]].rename(columns={"a": "s", "sector_a": "sec"}), old[["b", "sector_b"]].rename(columns={"b": "s", "sector_b": "sec"})]).drop_duplicates("s").set_index("s").sec
for l in ("pearson", "resid"):
    x = canon(old[old.layer == l]); x["w"] = x.comembership * x.quarters
    g = x.groupby(["a", "b"]).agg(w=("w", "sum"), quarters=("quarters", "sum")).reset_index(); g["comembership"] = g.w / g.quarters
    nb, M = neighbours(g, sec_old, f"locked labels, pairs merged, {l}"); res[("locked", l)] = nb; nb.to_csv(OUT / f"tree_neighbours_locked_fixed_{l}.csv", index=False)
# (2) 2023 labels, pairs merged
cp = canon(pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / "comem_panel_2023_part*.csv")))]))
meta = meta_with_old_subs(meta0); k = meta[meta.kept]; sec_new = k.groupby("sub_industry").sector_static.agg(lambda s: s.mode().iat[0]); sec_new[DPOS] = IT; sec_new["General Merchandise Stores"] = CD
for l in ("pearson", "resid"):
    g = cp[cp.layer == l].groupby(["a", "b"]).agg(comembership=("comembership", "mean"), quarters=("quarter", "size")).reset_index()
    nb, M = neighbours(g, sec_new, f"2023 labels, pairs merged, {l}"); res[("2023", l)] = nb; nb.to_csv(OUT / f"tree_neighbours_2023_fixed_{l}.csv", index=False)
    g.to_csv(OUT / f"subind_comembership_2023_fixed_{l}.csv", index=False)
    if l == "pearson":
        print(nb[~nb.same].sort_values("comembership", ascending=False)[["sub_industry", "sector", "nearest", "nearest_sector", "comembership"]].round(3).to_string(index=False))
        top = nb.sort_values("comembership", ascending=False).head(6); print(top[["sub_industry", "nearest", "comembership"]].round(3).to_string(index=False))
lp = res[("locked", "pearson")]; print("\nlocked-fixed pearson exceptions:"); print(lp[~lp.same].sort_values("comembership", ascending=False)[["sub_industry", "nearest", "nearest_sector", "comembership"]].round(3).to_string(index=False))
