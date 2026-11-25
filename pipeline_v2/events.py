"""Stage C: event-study trajectories/tests for the 2016 Real Estate and 2018 Communication Services reclassifications,
and the calm-vs-crisis sector interaction matrix.  Usage: python -m pipeline_v2.events"""
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind
from . import config as C

def rd(name): return pd.read_csv(C.TAB / f"{name}.csv")

def trajectories():
    coh = rd("sector_cohesion"); coh = coh[coh.scheme == "static"]; pm = rd("sector_pair_mixing"); ev = rd("event_group_mixing"); out = []
    def add(df, series, col):
        x = df[["horizon", "quarter", "layer", col]].rename(columns={col: "value"}); x["series"] = series; out.append(x)
    for sec, tag in (("Real Estate", "RE"), ("Communication Services", "CS"), ("Utilities", "UT"), ("Energy", "EN"), ("Financials", "FIN")):
        s = coh[coh.sector == sec]
        for col in ("ies", "ies_lift", "L_norm", "top_share", "conductance_w", "n"): add(s, f"{tag}_{col}", col)
    add(pm[(pm.a == "Financials") & (pm.b == "Real Estate")], "RE_FIN_mix_lift", "lift")
    for a, b in (("CS_media", "CS_telecom"), ("CS_interactive", "CS_media"), ("CS_interactive", "CS_telecom"), ("CS_interactive", "IT"), ("CD", "CS_media"),
                 ("CS_telecom", "CS_telecom"), ("CS_media", "CS_media"), ("CS_interactive", "CS_interactive")):
        add(ev[(ev.a == a) & (ev.b == b)], f"mix_{a}__{b}", "lift")
    t = pd.concat(out); t.to_csv(C.TAB / "event_trajectories.csv", index=False); return t

def tests(t):
    rows = []; qs = sorted(t.quarter.unique())
    spec = {"2016_real_estate": (C.RE_FIRST_Q, ["RE_ies", "RE_ies_lift", "RE_L_norm", "RE_top_share", "RE_FIN_mix_lift", "UT_ies", "EN_ies", "FIN_ies"]),
            "2018_comm_services": (C.CS_FIRST_Q, ["CS_ies", "CS_ies_lift", "CS_L_norm", "CS_top_share", "mix_CS_media__CS_telecom", "mix_CS_interactive__CS_media",
                                                  "mix_CS_interactive__CS_telecom", "mix_CS_interactive__IT", "mix_CD__CS_media", "UT_ies", "EN_ies"])}
    for event, (q0, series) in spec.items():
        i0 = qs.index(q0)
        for k in (8, 12):
            pre_q, post_q = qs[i0 - k:i0], qs[i0:i0 + k]
            for excl in (False, True):
                if excl and event != "2018_comm_services": continue
                pq = [q for q in post_q if not (excl and q in ("2020Q1", "2020Q2"))]
                for layer in ("pearson", "resid"):
                    for s in series:
                        x = t[(t.horizon == 63) & (t.layer == layer) & (t.series == s)].set_index("quarter").value
                        a, b = x.reindex(pre_q).dropna(), x.reindex(pq).dropna()
                        if len(a) < 3 or len(b) < 3: continue
                        mw = mannwhitneyu(a, b, alternative="two-sided"); tt = ttest_ind(a, b, equal_var=False)
                        rows.append(dict(event=event, horizon=63, layer=layer, series=s, window_quarters=k, exclude_covid=excl, pre_from=pre_q[0], pre_to=pre_q[-1], post_from=pq[0], post_to=pq[-1],
                                         n_pre=len(a), n_post=len(b), pre_mean=a.mean(), post_mean=b.mean(), diff=b.mean() - a.mean(), welch_t=tt.statistic, welch_p=tt.pvalue, mw_u=mw.statistic, mw_p=mw.pvalue))
    df = pd.DataFrame(rows); df.to_csv(C.TAB / "event_tests.csv", index=False); return df

def anticipation():
    """Before each reclassification: was the future sector already a block, and do today's labels fit better than the labels of the time?"""
    u = rd("unit_summary"); coh = rd("sector_cohesion"); coh = coh[coh.scheme == "static"]; rows = []
    for h in C.HORIZONS:
        for layer in ("pearson", "resid"):
            x = u[(u.horizon == h) & (u.layer == layer)].set_index("quarter"); d = x.ami_static_mean - x.ami_pit_mean
            for tag, lo, hi in (("pre_2016Q3", "2000Q1", "2016Q2"), ("2016Q3_2018Q3", "2016Q3", "2018Q3"), ("from_2018Q4", "2018Q4", "2099Q4")):
                dd = d[(d.index >= lo) & (d.index <= hi)]
                row = dict(horizon=h, layer=layer, period=tag, n_quarters=len(dd), ami_static=x.ami_static_mean.reindex(dd.index).mean(), ami_pit=x.ami_pit_mean.reindex(dd.index).mean(),
                           mean_diff=dd.mean(), share_static_higher=(dd > 0).mean())
                for sec, k in (("Real Estate", "RE"), ("Communication Services", "CS"), ("Utilities", "UT")):
                    s = coh[(coh.horizon == h) & (coh.layer == layer) & (coh.sector == sec)].set_index("quarter"); s = s[(s.index >= lo) & (s.index <= hi)]
                    row.update({f"{k}_ies": s.ies.mean(), f"{k}_ies_lift": s.ies_lift.mean(), f"{k}_L_norm": s.L_norm.mean(), f"{k}_top_share": s.top_share.mean(), f"{k}_n": s.n.mean()})
                rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(C.TAB / "taxonomy_anticipation.csv", index=False); return df

def interaction():
    pm = rd("sector_pair_mixing"); w = rd("window_scalars"); rows = []
    for h in C.HORIZONS:
        ws = w[w.horizon == h].set_index("quarter"); top = set(ws.index[ws.mean_rho_pearson >= ws.mean_rho_pearson.quantile(0.8)])
        for layer in ("pearson", "resid"):
            x = pm[(pm.horizon == h) & (pm.layer == layer)]
            for definition, crisis in (("nber", set(C.CRISIS_QUARTERS)), ("top_quintile_mean_corr", top)):
                x = x.assign(regime=np.where(x.quarter.isin(crisis), "crisis", "calm"))
                g = x.groupby(["a", "b", "regime"]).agg(lift=("lift", "mean"), edges=("edges", "mean"), n_quarters=("quarter", "nunique")).unstack("regime")
                g.columns = [f"{c}_{r}" for c, r in g.columns]; g = g.reset_index(); g["diff_lift"] = g.lift_crisis - g.lift_calm
                g.insert(0, "definition", definition); g.insert(0, "layer", layer); g.insert(0, "horizon", h); rows.append(g)
    df = pd.concat(rows); df.to_csv(C.TAB / "interaction_calm_crisis.csv", index=False)
    s = df.assign(kind=np.where(df.a == df.b, "within_sector", "between_sectors")).groupby(["horizon", "layer", "definition", "kind"])[["lift_calm", "lift_crisis", "diff_lift"]].mean().reset_index()
    s.to_csv(C.TAB / "interaction_summary.csv", index=False); return df, s

if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    t = trajectories(); e = tests(t)
    print(e[(e.window_quarters == 8) & (e.layer == "pearson")][["event", "series", "exclude_covid", "pre_mean", "post_mean", "diff", "welch_p", "mw_p"]].round(3).to_string(index=False))
    a = anticipation(); print(a[a.horizon == 126].round(3).to_string(index=False))
    d, s = interaction(); print(s[(s.horizon == 126)].round(3).to_string(index=False))
    x = d[(d.horizon == 126) & (d.layer == "pearson") & (d.definition == "nber") & (d.a != d.b)].sort_values("diff_lift")
    print(x.head(5)[["a", "b", "lift_calm", "lift_crisis", "diff_lift"]].round(2).to_string(index=False)); print(x.tail(5)[["a", "b", "lift_calm", "lift_crisis", "diff_lift"]].round(2).to_string(index=False))
