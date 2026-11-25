"""Stage F: robustness checks that need no new networks (126-day unless stated).
predict_inference: overlap-robust inference for the prediction increments.   event_placebo: the 8-before/8-after change at every possible date.
community_profile: homogeneity/completeness, beta-bucket alignment, persistence.   bucket_quality: next-quarter correlation inside communities vs inside sectors.
rmt_spectrum: eigenvalues of every window's correlation matrix against the Marchenko-Pastur noise edge (all horizons).
Usage: python -m pipeline_v2.checks [rmt]"""
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_mutual_info_score as AMI, homogeneity_completeness_v_measure as HCV
from . import config as C, universe as U
from .metrics import load_unit
from .networks import window

def nw_t(x, L):
    x = np.asarray(x, float); n = len(x); e = x - x.mean(); v = e @ e / n
    for l in range(1, L + 1): v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(v / n)

def predict_inference():
    p = pd.read_csv(C.TAB / "predict_quarterly.csv"); rows = []
    for (h, layer), g in p.groupby(["horizon", "layer"]):
        x = g.dropna(subset=["r2_oos_G"]).sort_values("quarter_t1"); step = {63: 1, 126: 2, 252: 4}[h]
        for name, d in (("communities over GICS", x.r2_oos_GC - x.r2_oos_G), ("communities over GICS + lag", x.r2_oos_GCL - x.r2_oos_GL)):
            s = d.iloc[::-1].iloc[::step]; rows.append(dict(horizon=h, community_layer=layer, increment=name, quarters=len(d), mean=d.mean(), t_naive=d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), t_newey_west_4=nw_t(d, 4),
                                                         nonoverlap_quarters=len(s), nonoverlap_mean=s.mean(), t_nonoverlap=s.mean() / (s.std(ddof=1) / np.sqrt(len(s))), share_positive_nonoverlap=(s > 0).mean()))
    pd.DataFrame(rows).to_csv(C.TAB / "predict_inference.csv", index=False)
    x = p[(p.horizon == C.CANONICAL)]; rows = []
    for layer, g in x.groupby("layer"):
        sc = (g.y_g1_c1 * g.n_g1_c1 + g.y_g0_c1 * g.n_g0_c1) / (g.n_g1_c1 + g.n_g0_c1); ss = (g.y_g1_c1 * g.n_g1_c1 + g.y_g1_c0 * g.n_g1_c0) / (g.n_g1_c1 + g.n_g1_c0); d = sc - ss
        rows.append(dict(community_layer=layer, quarters=len(g), same_community=sc.mean(), same_sector=ss.mean(), diff=d.mean(), t_newey_west_4=nw_t(d, 4), share_community_higher=(d > 0).mean(),
                         pairs_same_community=(g.n_g1_c1 + g.n_g0_c1).mean(), pairs_same_sector=(g.n_g1_c1 + g.n_g1_c0).mean()))
    pd.DataFrame(rows).to_csv(C.TAB / "bucket_quality.csv", index=False)

def event_placebo():
    t = pd.read_csv(C.TAB / "event_trajectories.csv"); t = t[t.horizon == 63]; rows = []
    for layer in ("pearson", "resid"):
        for s, q0 in (("RE_ies", C.RE_FIRST_Q), ("RE_FIN_mix_lift", C.RE_FIRST_Q), ("FIN_ies", C.RE_FIRST_Q), ("UT_ies", C.RE_FIRST_Q), ("CS_ies", C.CS_FIRST_Q), ("CS_top_share", C.CS_FIRST_Q), ("UT_ies", C.CS_FIRST_Q)):
            x = t[(t.series == s) & (t.layer == layer)].sort_values("quarter").set_index("quarter").value.dropna(); qs = list(x.index)
            d = pd.Series({qs[i]: x.iloc[i:i + 8].mean() - x.iloc[i - 8:i].mean() for i in range(8, len(qs) - 7)})
            if q0 not in d.index: continue
            a = d[q0]; o = d.drop(q0); rows.append(dict(layer=layer, series=s, event=q0, actual_diff=a, other_dates=len(o), sd_other_dates=o.std(), p05=o.quantile(0.05), p95=o.quantile(0.95), share_other_dates_larger=(o.abs() >= abs(a)).mean()))
    pd.DataFrame(rows).to_csv(C.TAB / "event_placebo.csv", index=False)

def community_profile():
    R, meta = U.load(); mk = meta[meta.kept].set_index("node"); rows = []; hist = {}
    for h, q, pos in U.units(R.index):
        if h != C.CANONICAL: continue
        z = load_unit(h, q); nodes = list(z["nodes"]); lab = U.pit_labels(meta, q).reindex(nodes).to_numpy(object); X = window(R, pos, h).to_numpy(float)
        m = X.mean(1); mc = m - m.mean(); b = (X - X.mean(0)).T @ mc / (mc @ mc); bq = pd.qcut(pd.Series(b).rank(method="first"), len(set(lab)), labels=False).to_numpy(); ix = {n: i for i, n in enumerate(nodes)}
        for layer in C.LAYERS:
            parts = z[f"{layer}_parts"]; best = parts[int(np.argmax(z[f"{layer}_q"]))]; hc = np.array([HCV(lab, p)[:2] for p in parts])
            r = dict(quarter=q, layer=layer, homogeneity=hc[:, 0].mean(), completeness=hc[:, 1].mean(), ami_sector=np.mean([AMI(lab, p) for p in parts]), ami_beta_groups=np.mean([AMI(bq, p) for p in parts]), ami_sector_vs_beta_groups=AMI(lab, bq))
            for lag in (1, 2):
                past = hist.get(layer, [])
                if len(past) >= lag:
                    pix, pb = past[-lag]; common = [n for n in nodes if n in pix]; r[f"persistence_lag{lag}"] = AMI(pb[[pix[n] for n in common]], best[[ix[n] for n in common]])
            hist.setdefault(layer, []).append((ix, best)); rows.append(r)
    d = pd.DataFrame(rows); d["layer"] = d.layer.replace("null", "shuffled"); d.to_csv(C.TAB / "community_profile.csv", index=False)
    print(d.groupby("layer")[["homogeneity", "completeness", "ami_sector", "ami_beta_groups", "ami_sector_vs_beta_groups", "persistence_lag1", "persistence_lag2"]].mean().round(3).to_string())

def rmt_spectrum():
    """Noise edge lambda+ = s2 (1 + sqrt(N/T))^2 with s2 = 1 - lambda1/N (market mode taken out of the noise variance, Laloux et al. 1999)."""
    R, _ = U.load(); rows = []
    for h, q, pos in U.units(R.index):
        X = window(R, pos, h).to_numpy(float); T, N = X.shape; lam = np.linalg.eigvalsh(np.corrcoef(X.T))[::-1]; qq = N / T; edge = (1 + np.sqrt(qq)) ** 2; adj = (1 - lam[0] / N) * edge; k = int((lam > adj).sum())
        rows.append(dict(horizon=h, quarter=q, N=N, T=T, n_over_t=qq, lambda1=lam[0], lambda1_share=lam[0] / N, edge=edge, edge_adj=adj, n_above_edge=k, modes_2_10_above=int((lam[1:10] > adj).sum()),
                         var_share_modes_above_ex1=lam[1:k].sum() / N, **{f"lam{j}_over_edge": lam[j - 1] / adj for j in range(2, 16)}))
    d = pd.DataFrame(rows); d.to_csv(C.TAB / "rmt_spectrum.csv", index=False); print(d.groupby("horizon").mean(numeric_only=True).round(3).T.to_string())

if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["rmt"]: rmt_spectrum(); sys.exit()
    predict_inference(); event_placebo(); community_profile(); rmt_spectrum()
    for n in ("predict_inference", "bucket_quality", "event_placebo"): print(pd.read_csv(C.TAB / f"{n}.csv").round(3).to_string(index=False))
