from rcommon import *
pd.set_option("display.width", 250)
for src in ("main", "strict"):
    d = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob(f"card_{src}_part*.csv"))]); d.to_csv(OUT / f"card_{src}.csv", index=False)
m = pd.read_csv(OUT / "card_main.csv"); s = pd.read_csv(OUT / "card_strict.csv")
cols = ["n", "pearson_ies", "pearson_ies_star_label", "pearson_ies_star_degree", "pearson_top_share", "pearson_top_null_degree", "market_effect", "pearson_mean_degree", "pearson_ies_null_label", "pearson_ies_null_degree"]
A = m.groupby("sector")[cols].mean(); B = s.groupby("sector")[["n", "pearson_ies_star_label", "pearson_top_share", "market_effect"]].mean().add_prefix("strict_")
T = A.join(B).sort_values("pearson_ies_star_label", ascending=False); print(T.round(3).to_string())
print("rank corr label vs degree null:", round(spearman(T.pearson_ies_star_label, T.pearson_ies_star_degree), 3))
print("rank corr ever vs strict IES*:", round(spearman(T.pearson_ies_star_label, T.strict_pearson_ies_star_label), 3))
print("rank corr ever vs strict market effect:", round(spearman(T.market_effect, T.strict_market_effect), 3))
print("max abs diff IES* label-degree:", (T.pearson_ies_star_label - T.pearson_ies_star_degree).abs().max().round(3))
T.to_csv(OUT / "card_summary.csv")
