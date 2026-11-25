"""R4 (both reviewers: nulls read as absence): intervals and equivalence bounds for the recession and reclassification
tests, and the reclassifications re-dated to their announcements (10 Nov 2014 for Real Estate, 15 Nov 2017 for
Communication Services).
Recession: for each sector, the 95% and 90% intervals for the recession-minus-calm difference are obtained by inverting
the block placebo (observed difference minus the placebo quantiles). The 90% interval is the two one-sided test (TOST):
effects outside it are rejected at the 5% level in each direction.
Events: change = mean of 8 quarters after minus 8 before (63-day, fixed groups by today's labels); Welch 95%/90%
intervals; and the same change at every other date with a full 8+8 window (empirical 2.5/97.5 percentiles and rank)."""
from rcommon import *
from scipy import stats
pd.set_option("display.width", 250)
card = pd.read_csv(OUT / "card_main.csv"); Q = sorted(card.quarter.unique()); rows = []
for s, g in card.groupby("sector"):
    g = g.set_index("quarter").sort_index()
    for col in ("pearson_ies", "pearson_ies_star_label", "pearson_top_share", "market_effect"):
        x = g[col].to_numpy(float); qs = list(g.index); cr = np.array([q in CR for q in qs])
        has08 = any(q in CR and q.startswith("200") for q in qs); has20 = any(q in CR and q.startswith("2020") for q in qs)
        obs = x[cr].mean() - x[~cr].mean(); M = placements(qs, has08, has20); d = np.array([x[m].mean() - x[~m].mean() for m in M])
        lo95, hi95 = obs - np.quantile(d, .975), obs - np.quantile(d, .025); lo90, hi90 = obs - np.quantile(d, .95), obs - np.quantile(d, .05)
        rows.append(dict(sector=s, series=col, rec_q=int(cr.sum()), calm=x[~cr].mean(), recession=x[cr].mean(), diff=obs, lo95=lo95, hi95=hi95,
                         lo90=lo90, hi90=hi90, equiv_bound=max(abs(lo90), abs(hi90)), p_block=(np.abs(d) >= abs(obs) - 1e-12).mean(), placements=len(d)))
rec = pd.DataFrame(rows); rec.to_csv(OUT / "recession_intervals.csv", index=False)
print(rec[rec.series == "pearson_ies"].sort_values("diff").round(3).to_string(index=False))
ev = pd.read_csv("../../data/processed/v2/tables/event_trajectories.csv"); ev = ev[ev.horizon == 63]
EVENTS = [("2016 implementation", "2016Q3"), ("2014 announcement", "2014Q4"), ("2018 implementation", "2018Q4"), ("2017 announcement", "2017Q4")]
SER = {"2016": ["RE_ies", "RE_top_share", "RE_FIN_mix_lift", "FIN_ies", "UT_ies", "EN_ies"], "2014": ["RE_ies", "RE_top_share", "RE_FIN_mix_lift", "FIN_ies", "UT_ies", "EN_ies"],
       "2018": ["CS_ies", "CS_top_share", "mix_CS_interactive__IT", "UT_ies", "EN_ies"], "2017": ["CS_ies", "CS_top_share", "mix_CS_interactive__IT", "UT_ies", "EN_ies"]}
out = []
for name, eq in EVENTS:
    for layer in ("pearson", "resid"):
        for sname in SER[name[:4]]:
            x = ev[(ev.layer == layer) & (ev.series == sname)].set_index("quarter").value.sort_index(); qs = list(x.index); v = x.to_numpy(float); k = qs.index(eq)
            pre, post = v[k - 8:k], v[k:k + 8]; diff = post.mean() - pre.mean()
            se = np.sqrt(pre.var(ddof=1) / 8 + post.var(ddof=1) / 8); dfw = se ** 4 / ((pre.var(ddof=1) / 8) ** 2 / 7 + (post.var(ddof=1) / 8) ** 2 / 7)
            t95, t90 = stats.t.ppf(.975, dfw), stats.t.ppf(.95, dfw)
            others = np.array([v[j:j + 8].mean() - v[j - 8:j].mean() for j in range(8, len(v) - 7) if j != k])
            out.append(dict(event=name, layer=layer, series=sname, pre=pre.mean(), post=post.mean(), diff=diff, lo95=diff - t95 * se, hi95=diff + t95 * se,
                            lo90=diff - t90 * se, hi90=diff + t90 * se, equiv_bound=max(abs(diff - t90 * se), abs(diff + t90 * se)), welch_p=2 * stats.t.sf(abs(diff / se), dfw),
                            other_p025=np.quantile(others, .025), other_p975=np.quantile(others, .975), share_other_larger=(np.abs(others) >= abs(diff)).mean(), n_other=len(others)))
E = pd.DataFrame(out); E["bh_p"] = bh(E.welch_p.values); E.to_csv(OUT / "event_intervals.csv", index=False)
print(E.round(3).to_string(index=False))
