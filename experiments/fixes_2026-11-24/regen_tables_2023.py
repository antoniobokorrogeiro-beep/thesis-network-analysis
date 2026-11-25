"""tab_card, tab_recession and tab_mixing_pit with the approved 24 Nov numbers (2023 labels), same layout as the 23 Nov versions.
Usage (repo root): python experiments/fixes_2026-11-24/regen_tables_2023.py <out dir>"""
import sys, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE / "out"; T = HERE.parents[1] / "data/processed/v2/tables_2023"; D = Path(sys.argv[1])
ORDER = ["Energy", "Utilities", "Real Estate", "Financials", "Health Care", "Information Technology", "Consumer Staples", "Industrials", "Consumer Discretionary", "Materials",
         "Telecommunication Services", "Communication Services"]
def f(x, k=3): return ("$-$" if x < 0 else "") + f"{abs(x):.{k}f}"
cs = pd.read_csv(OUT / "card_summary_compare.csv"); cs = cs[cs.scheme == "pit2023"].set_index("sector")
coh = pd.read_csv(T / "sector_cohesion.csv"); coh = coh[(coh.scheme == "pit") & (coh.horizon == 126) & (coh.layer == "pearson")]; lift = coh.groupby("sector").ies_lift.mean()
st = pd.read_csv(T / "check_sector_stability.csv"); cv = st[st.layer == "pearson"].set_index("sector").cv_63
order = cs.size_neutral.sort_values(ascending=False).index.tolist()
L = ["% generated 2026-11-25 by experiments/fixes_2026-11-24/regen_tables_2023.py from out/card_summary_compare.csv (pit2023) and tables_2023 (lift, CV)",
     r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}", r"\toprule",
     r" & & & \multicolumn{3}{c}{Cohesion} & \multicolumn{2}{c}{Market effect} & \multicolumn{3}{c}{Granularity} & Stability \\",
     r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-11}\cmidrule(l){12-12}",
     r"Sector & Qtrs & $\bar n$ & IES & Size-neutral & Lift & $\Delta_s$ & $t_{\mathrm{NW}}$ & Comm. & vs chance & Top share & CV \\", r"\midrule"]
for s in order:
    r = cs.loc[s]
    L.append(f"{s} & {int(r.quarters)} & {r.n:.1f} & {r.ies:.3f} & {r.size_neutral:.3f} & {lift[s]:.1f} & {f(r.market_effect)} & {f(r.t_nw4, 1)} & {r.k_comm:.1f} & {r.k_ratio:.2f} & {r.top_share:.3f} & {cv[s]:.3f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; (D / "tab_card.tex").write_text("\n".join(L) + "\n")
# recession: cohesion and largest-community share, block placebo, with Benjamini-Hochberg over the sector tests
r = pd.read_csv(OUT / "regime_checks_pit2023.csv"); a = r[(r.kind == "sector") & (r.series == "pearson_ies")].set_index("a"); b = r[(r.kind == "sector") & (r.series == "pearson_top_share")].set_index("a")
L = ["% generated 2026-11-25 by experiments/fixes_2026-11-24/regen_tables_2023.py from out/regime_checks_pit2023.csv (2023 labels, Pearson, 126-day); q_BH over all sector tests",
     r"\begin{tabular}{@{}lrrrrrrrrrrr@{}}", r"\toprule",
     r" & & \multicolumn{5}{c}{Cohesion (IES)} & \multicolumn{5}{c}{Share in largest community} \\", r"\cmidrule(lr){3-7}\cmidrule(l){8-12}",
     r"Sector & Rec.\ qtrs & Calm & Recession & Diff. & $p_{\mathrm{block}}$ & $q_{\mathrm{BH}}$ & Calm & Recession & Diff. & $p_{\mathrm{block}}$ & $q_{\mathrm{BH}}$ \\", r"\midrule"]
for s in order:
    x, y = a.loc[s], b.loc[s]
    L.append(f"{s} & {int(x.recession_quarters)} & {x.calm:.3f} & {x.recession:.3f} & {f(x['diff'])} & {x.p_block:.2f} & {x.p_bh_all_sector_tests:.2f} & {y.calm:.3f} & {y.recession:.3f} & {f(y['diff'])} & {y.p_block:.2f} & {y.p_bh_all_sector_tests:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; (D / "tab_recession.tex").write_text("\n".join(L) + "\n")
# sector-pair mixing: the ten largest recession increases in lift among pairs present in all 82 quarters
p = r[r.kind == "pair_pearson"].copy(); p = p[(p.quarters == p.quarters.max()) & (p.a != p.b)].sort_values("diff", ascending=False).head(10)
ms = r[r.kind.str.startswith("mix_summary")]
summ = "; ".join(f"{k.replace('mix_summary_', '')} {s_}: {c:.3f} to {e:.3f}, p={pb:.2f}" for k, s_, c, e, pb in ms[["kind", "series", "calm", "recession", "p_block"]].itertuples(index=False))
L = ["% generated 2026-11-25 by experiments/fixes_2026-11-24/regen_tables_2023.py from out/regime_checks_pit2023.csv (2023 labels, Pearson, 126-day)",
     f"% sector pairs present in all {int(p.quarters.max())} quarters; summary: {summ}", r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
     r"Sector A & Sector B & Lift calm & Lift recession & Difference & $p_{\mathrm{block}}$ & $q_{\mathrm{BH}}$ \\", r"\midrule"]
for x in p.itertuples():
    L.append(f"{x.a} & {x.b} & {x.calm:.2f} & {x.recession:.2f} & {f(x.diff, 2)} & {x.p_block:.3f} & {x.p_bh_pairs:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; (D / "tab_mixing_pit.tex").write_text("\n".join(L) + "\n")
print("written tab_card, tab_recession, tab_mixing_pit")
