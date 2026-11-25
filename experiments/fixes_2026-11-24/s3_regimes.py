"""Fix A3: recession block placebo (6+2-quarter blocks) on the 2023-aware card and sector-pair mixing, with Benjamini-Hochberg.
Logic copied from experiments/checks_2026-11-23/regimes.py."""
from common import *
R, meta = U.load(); Q = [q for h, q, p in U.units(R.index) if h == 126]; CR = set(C.CRISIS_QUARTERS)
rows = []
for q in Q:
    z = load_unit(126, q); nodes = z["nodes"]; n = len(nodes)
    lab = pit_labels_2023(meta, q).reindex(nodes).where(lambda s: s.notna(), None).to_numpy(object)
    for layer in ("pearson", "resid"):
        e = z[f"{layer}_edges"]; deg = np.bincount(e.ravel(), minlength=n).astype(float)
        for s, r, obs, exp, lift in group_mixing(e, deg, lab): rows.append(dict(quarter=q, layer=layer, a=s, b=r, edges=obs, expected=exp, lift=lift))
mix = pd.DataFrame(rows); mix.to_csv(OUT / "pair_mixing_pit2023_126.csv", index=False)
def block_placebo(series):
    qs = list(series.index); x = series.to_numpy(float); crisis = np.array([q in CR for q in qs])
    if crisis.sum() == 0 or (~crisis).sum() == 0: return np.nan, 0, np.nan
    obs = x[crisis].mean() - x[~crisis].mean()
    has08 = any(q in CR and q.startswith("200") for q in qs); has20 = any(q in CR and q.startswith("2020") for q in qs); T = len(qs); diffs = []
    for s6, s2 in itertools.product(range(T - 5) if has08 else [None], range(T - 1) if has20 else [None]):
        m = np.zeros(T, bool)
        if s6 is not None: m[s6:s6 + 6] = True
        if s2 is not None:
            if m[s2:s2 + 2].any(): continue
            m[s2:s2 + 2] = True
        diffs.append(x[m].mean() - x[~m].mean())
    diffs = np.array(diffs); return obs, len(diffs), (np.abs(diffs) >= abs(obs) - 1e-12).mean()
out = []; card = pd.read_csv(OUT / "card_pit2023.csv")
for s, g in card.groupby("sector"):
    g = g.set_index("quarter").reindex([q for q in Q if q in set(g.quarter)])
    for col in ("pearson_ies", "resid_ies", "pearson_top_share", "market_effect"):
        obs, npl, p = block_placebo(g[col]); out.append(dict(kind="sector", series=col, a=s, b="", quarters=len(g), recession_quarters=sum(q in CR for q in g.index),
            calm=g[col][[q not in CR for q in g.index]].mean(), recession=g[col][[q in CR for q in g.index]].mean(), diff=obs, placements=npl, p_block=p))
for layer in ("pearson", "resid"):
    m = mix[mix.layer == layer]
    for (a, b), g in m.groupby(["a", "b"]):
        g = g.set_index("quarter")["lift"].reindex([q for q in Q if q in set(g.quarter)]); obs, npl, p = block_placebo(g)
        out.append(dict(kind=f"pair_{layer}", series="lift", a=a, b=b, quarters=len(g), recession_quarters=sum(q in CR for q in g.index),
            calm=g[[q not in CR for q in g.index]].mean(), recession=g[[q in CR for q in g.index]].mean(), diff=obs, placements=npl, p_block=p))
    w = m[m.a == m.b].groupby("quarter").lift.mean(); bt = m[m.a != m.b].groupby("quarter").lift.mean()
    for nm, ser in (("within", w), ("between", bt)):
        ser = ser.reindex(Q); obs, npl, p = block_placebo(ser)
        out.append(dict(kind=f"mix_summary_{layer}", series=nm, a="", b="", quarters=len(ser), recession_quarters=8, calm=ser[[q not in CR for q in Q]].mean(),
            recession=ser[[q in CR for q in Q]].mean(), diff=obs, placements=npl, p_block=p))
o = pd.DataFrame(out)
sec = o.kind == "sector"
o.loc[sec, "p_bh_within_series"] = o[sec].groupby("series").p_block.transform(lambda p: pd.Series(bh(p.values), index=p.index))
o.loc[sec, "p_bh_all_sector_tests"] = bh(o.loc[sec, "p_block"].values)
for k in ("pair_pearson", "pair_resid"):
    mk = o.kind == k; o.loc[mk, "p_bh_pairs"] = bh(o.loc[mk, "p_block"].values)
o.to_csv(OUT / "regime_checks_pit2023.csv", index=False)
pd.set_option("display.width", 250)
x = o[sec & o.series.isin(["pearson_ies", "pearson_top_share"])].sort_values(["series", "p_block"])
print(x[["series", "a", "recession_quarters", "calm", "recession", "diff", "placements", "p_block", "p_bh_within_series", "p_bh_all_sector_tests"]].round(3).to_string(index=False))
print(o[o.kind.str.startswith("mix_summary")][["kind", "series", "calm", "recession", "p_block"]].round(3).to_string(index=False))
pp = o[o.kind == "pair_pearson"].sort_values("p_block"); print("pairs:", len(pp), "p<0.05:", (pp.p_block < 0.05).sum(), "min BH:", pp.p_bh_pairs.min().round(3))
print(pp.head(5)[["a", "b", "calm", "recession", "p_block", "p_bh_pairs"]].round(3).to_string(index=False))
