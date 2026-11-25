from rcommon import *
pd.set_option("display.width", 250)
b = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("baseline_part*.csv"))]); b.to_csv(OUT / "baseline.csv", index=False)
card = pd.read_csv(OUT / "card_main.csv"); T = pd.read_csv(OUT / "card_summary.csv").set_index("sector")
bb = b.pivot_table(index="sector", columns="layer", values=["within", "excess"], aggfunc="mean"); bb.columns = [f"{a}_{l}" for a, l in bb.columns]
J = T[["pearson_ies_star_label", "pearson_top_share", "pearson_k_comm" if "pearson_k_comm" in T else "pearson_ies"]].join(bb)
J = J.join(card.groupby("sector")[["pearson_k_comm", "pearson_k_null_label"]].mean())
print(J.sort_values("pearson_ies_star_label", ascending=False).round(3).to_string())
print("rank corr IES* vs excess within-corr (Pearson):", round(spearman(J.pearson_ies_star_label, J.excess_pearson), 3))
print("rank corr IES* vs raw within-corr (Pearson):", round(spearman(J.pearson_ies_star_label, J.within_pearson), 3))
print("rank corr top share vs excess within (Pearson):", round(spearman(J.pearson_top_share, J.excess_pearson), 3))
print("rank corr market effect vs excess change (resid-pearson):", round(spearman(T.market_effect, J.excess_resid - J.excess_pearson), 3))
# quarter-level: does the baseline track IES* within sector over time?
x = card[["quarter", "sector", "pearson_ies_star_label"]].merge(b[b.layer == "pearson"][["quarter", "sector", "excess"]], on=["quarter", "sector"])
print("pooled quarter-sector corr IES* vs excess:", round(np.corrcoef(x.pearson_ies_star_label, x.excess)[0, 1], 3))
print("mean within-sector time-series corr:", round(x.groupby("sector").apply(lambda g: np.corrcoef(g.pearson_ies_star_label, g.excess)[0, 1]).mean(), 3))
J.to_csv(OUT / "baseline_summary.csv")
# ---- profiles: per-quarter assignment with the thesis rule, block-bootstrap CI of the mean IES*
c = card.copy(); c["ies_star"] = c.pearson_ies_star_label
c["profile"] = np.where((c.ies_star >= .70) & (c.pearson_top_share >= .70), "block", np.where(c.ies_star >= .40, "split", "loose"))
P = pd.crosstab(c.sector, c.profile, normalize="index")
rng = np.random.default_rng(7); ci = {}
for s, g in c.groupby("sector"):
    x = g.sort_values("quarter").ies_star.to_numpy(); T_ = len(x); L = 4; bs = []
    for _ in range(2000):
        st = rng.integers(0, T_ - L + 1, size=int(np.ceil(T_ / L))); bs.append(np.concatenate([x[k:k + L] for k in st])[:T_].mean())
    ci[s] = (x.mean(), *np.quantile(bs, [.025, .975]))
CI = pd.DataFrame(ci, index=["mean", "lo95", "hi95"]).T
print(P.join(CI).sort_values("mean", ascending=False).round(3).to_string())
m = CI["mean"].sort_values(ascending=False); print("gaps between consecutive sectors:"); print((m - m.shift(-1)).round(3).to_string())
P.join(CI).to_csv(OUT / "profiles.csv")
