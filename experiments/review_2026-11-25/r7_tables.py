"""R7: LaTeX tables for the review analyses, written into thesis_novaims_v4/tables. Reads out/ of this folder and the
2023 tables of the regen bundle. Usage: python r7_tables.py"""
from rcommon import *
D = HERE.parents[1] / "thesis_novaims_v4" / "tables"; T23 = HERE.parents[1] / "data/processed/v2/tables_2023"
ORDER = ["Energy", "Utilities", "Real Estate", "Financials", "Health Care", "Information Technology", "Consumer Staples", "Industrials",
         "Consumer Discretionary", "Materials", "Telecommunication Services", "Communication Services"]
def f(x, k=3):
    if pd.isna(x): return "--"
    return ("$-$" if x < 0 else "") + f"{abs(x):.{k}f}"
def write(name, cols, rows, src):
    L = [f"% generated 2026-11-25 by experiments/review_2026-11-25/r7_tables.py ({src})", r"\begin{tabular}{@{}" + cols + "@{}}", r"\toprule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    (D / f"{name}.tex").write_text("\n".join(L) + "\n"); print("wrote", name)
# (a) card checks: two nulls, two universes
S = pd.read_csv(OUT / "card_summary.csv").set_index("sector")
rows = [r" & \multicolumn{3}{c}{Size-neutral cohesion} & \multicolumn{2}{c}{Market effect} & \multicolumn{2}{c}{Largest-community share} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
        r"Sector & Label null & Degree null & Strict members & Ever members & Strict & Ever members & Strict \\", r"\midrule"]
for s in ORDER:
    r = S.loc[s]; rows.append(f"{s} & {f(r.pearson_ies_star_label)} & {f(r.pearson_ies_star_degree)} & {f(r.strict_pearson_ies_star_label)} & {f(r.market_effect)} & {f(r.strict_market_effect)} & {f(r.pearson_top_share)} & {f(r.strict_pearson_top_share)} \\\\")
rows += [r"\midrule", f"Rank correlation with first column & & {spearman(S.pearson_ies_star_label, S.pearson_ies_star_degree):.3f} & {spearman(S.pearson_ies_star_label, S.strict_pearson_ies_star_label):.3f} & & {spearman(S.market_effect, S.strict_market_effect):.3f} & & {spearman(S.pearson_top_share, S.strict_pearson_top_share):.3f} \\\\"]
write("tab_card_checks", "lrrrrrrr", rows, "out/card_summary.csv")
# (b) non-network baseline
B = pd.read_csv(OUT / "baseline_summary.csv").set_index("sector")
rows = [r"Sector & Size-neutral cohesion & Within-sector corr. & Excess corr. & Excess corr., residual & Largest-community share \\", r"\midrule"]
for s in ORDER:
    r = B.loc[s]; rows.append(f"{s} & {f(r.pearson_ies_star_label)} & {f(r.within_pearson)} & {f(r.excess_pearson)} & {f(r.excess_resid)} & {f(r.pearson_top_share)} \\\\")
rows += [r"\midrule", f"Rank correlation with size-neutral cohesion & & {spearman(B.pearson_ies_star_label, B.within_pearson):.2f} & {spearman(B.pearson_ies_star_label, B.excess_pearson):.2f} & {spearman(B.pearson_ies_star_label, B.excess_resid):.2f} & {spearman(B.pearson_ies_star_label, B.pearson_top_share):.2f} \\\\"]
write("tab_baseline", "lrrrrr", rows, "out/baseline_summary.csv")
# (c) profiles
P = pd.read_csv(OUT / "profiles.csv").set_index("sector"); m = P["mean"].sort_values(ascending=False); gap = (m - m.shift(-1)).dropna()
cut = gap.nlargest(2).index.tolist(); grp = {}; g = "Block"
for s in m.index:
    grp[s] = g
    if s in cut: g = "Cohesive but split" if g == "Block" else "Loose"
rows = [r" & & & \multicolumn{3}{c}{Share of quarters under fixed cut-offs} & \\", r"\cmidrule(lr){4-6}",
        r"Sector & Mean IES$^{*}$ & 95\% interval & Block & Split & Loose & Gap to next & Profile \\", r"\midrule"]
for s in m.index:
    r = P.loc[s]; rows.append(f"{s} & {f(r['mean'])} & [{f(r.lo95)}, {f(r.hi95)}] & {f(r.block, 2)} & {f(r.split, 2)} & {f(r.loose, 2)} & {f(gap.get(s, np.nan))} & {grp[s]} \\\\")
write("tab_profiles", "lrcrrrrl", rows, "out/profiles.csv; profile = cut at the two largest gaps"); pd.Series(grp).to_csv(OUT / "profile_groups.csv")
# (d) recession intervals
R = pd.read_csv(OUT / "recession_intervals.csv"); R = R[R.series == "pearson_ies"].set_index("sector")
rows = [r"Sector & Rec.\ qtrs & Difference & 95\% interval & 90\% interval & Equivalence bound & $p_{\mathrm{block}}$ \\", r"\midrule"]
for s in ORDER:
    r = R.loc[s]; rows.append(f"{s} & {int(r.rec_q)} & {f(r['diff'])} & [{f(r.lo95)}, {f(r.hi95)}] & [{f(r.lo90)}, {f(r.hi90)}] & {f(r.equiv_bound)} & {r.p_block:.2f} \\\\")
write("tab_rec_intervals", "lrrcccr", rows, "out/recession_intervals.csv")
# (e) event intervals
E = pd.read_csv(OUT / "event_intervals.csv")
NAME = {"RE_ies": "Real Estate cohesion", "RE_top_share": "Real Estate largest-community share", "RE_FIN_mix_lift": "Real Estate--Financials mixing",
        "FIN_ies": "Financials cohesion", "UT_ies": "Utilities cohesion (placebo)", "EN_ies": "Energy cohesion (placebo)",
        "CS_ies": "Comm.\\ Services cohesion", "CS_top_share": "Comm.\\ Services largest-community share", "mix_CS_interactive__IT": "Interactive media--IT mixing"}
keep = ["RE_ies", "RE_top_share", "FIN_ies", "UT_ies", "EN_ies", "CS_ies", "CS_top_share"]
rows = [r"Event & Layer & Series & Change & 90\% interval & Welch $p$ & BH $p$ & Other dates larger \\", r"\midrule"]
for ev in ["2014 announcement", "2016 implementation", "2017 announcement", "2018 implementation"]:
    first = True
    for layer in ("pearson", "resid"):
        for _, r in E[(E.event == ev) & (E.layer == layer) & E.series.isin(keep)].iterrows():
            rows.append(f"{ev if first else ''} & {'Pearson' if layer == 'pearson' else 'Residual'} & {NAME[r.series]} & {f(r['diff'])} & [{f(r.lo90)}, {f(r.hi90)}] & {r.welch_p:.3f} & {r.bh_p:.3f} & {r.share_other_larger:.2f} \\\\"); first = False
    rows.append(r"\midrule")
rows = rows[:-1]; write("tab_event_intervals", "lllrcrrr", rows, "out/event_intervals.csv")
# (f) betas
Bt = pd.read_csv(OUT / "sector_betas.csv").set_index("sector"); me = S.market_effect
rows = [r"Sector & Beta, calm & Beta, recession & $|\beta_{\mathrm{calm}} - 1|$ & Market effect \\", r"\midrule"]
for s in [x for x in ORDER if x in Bt.index]:
    r = Bt.loc[s]; rows.append(f"{s} & {r.calm:.2f} & {r.recession:.2f} & {r.dist_from_1_calm:.2f} & {f(me.get(s, np.nan))} \\\\")
write("tab_betas", "lrrrr", rows, "data/processed/v2/tables/sector_beta.csv; market effect from out/card_summary.csv")
# (g) strict forecast
F = pd.read_csv(OUT / "strict_ladder_summary.csv").set_index("bench")
LBL = {"G": "Sector", "GS": "Sector and sub-industry", "GB": "Sector and past correlation of the two sectors", "GL": "Sector and past correlation of the pair",
       "GBL3": "Sector, both past correlations, cubic in the pair's", "GSBL3": "All of the above and sub-industry"}
rows = [r"Benchmark & $R^2$ without & $R^2$ with & Gain & $t_{\mathrm{NW}}$ & $t$ non-overlap & Quarters with a gain \\", r"\midrule"]
for k, lab in LBL.items():
    r = F.loc[k]; rows.append(f"{lab} & {r.r2_bench:.4f} & {r.r2_with:.4f} & {r.gain:.4f} & {r.t_nw4:.1f} & {r.t_nonoverlap:.1f} & {100 * r.share_pos:.0f}\\% \\\\")
write("tab_strict_forecast", "p{0.36\\textwidth}rrrrrr", rows, "out/strict_ladder_summary.csv")
# (h) stability, 63-day columns only
St = pd.read_csv(T23 / "check_sector_stability.csv"); St = St[St.layer == "pearson"].set_index("sector")
rows = [r"Sector & Qtrs (63 d) & CV & Lag-1 autocorr. \\", r"\midrule"]
for s in St.sort_values("cv_63").index: r = St.loc[s]; rows.append(f"{s} & {int(r.quarters_63)} & {r.cv_63:.3f} & {f(r.ac1_63)} \\\\")
write("tab_check_stability", "lrrr", rows, "data/processed/v2/tables_2023/check_sector_stability.csv, 63-day columns only")
# readable series names in the event tables
REN = {"RE\\_ies\\_lift": "RE lift", "RE\\_ies": "RE cohesion", "RE\\_L\\_norm": "RE path length", "RE\\_top\\_share": "RE largest share", "RE\\_FIN\\_mix\\_lift": "RE--Financials mixing",
       "UT\\_ies": "Utilities cohesion", "EN\\_ies": "Energy cohesion", "FIN\\_ies": "Financials cohesion", "CS\\_ies\\_lift": "CS lift", "CS\\_ies": "CS cohesion",
       "CS\\_L\\_norm": "CS path length", "CS\\_top\\_share": "CS largest share", "mix\\_CS\\_media\\_\\_CS\\_telecom": "Media--telecom mixing",
       "mix\\_CS\\_interactive\\_\\_CS\\_media": "Interactive--media mixing", "mix\\_CS\\_interactive\\_\\_CS\\_telecom": "Interactive--telecom mixing",
       "mix\\_CS\\_interactive\\_\\_IT": "Interactive--IT mixing", "mix\\_CD\\_\\_CS\\_media": "Cons.\\ Discr.--media mixing"}
for name in ("tab_placebo", "tab_event_tests_re", "tab_event_tests_cs"):
    p = D / f"{name}.tex"; t = p.read_text()
    for k in sorted(REN, key=len, reverse=True): t = t.replace("\\texttt{" + k + "}", REN[k]).replace(k, REN[k])
    p.write_text(t); print("renamed series in", name, "left:", t.count("\\_"))
p = D / "tab_subindustry.tex"; t = p.read_text(); t = t.replace("Data Processing \\& Outsourced Services & Financials", "Data Processing \\& Outsourced Services & Information Technology$^{a}$"); p.write_text(t)
