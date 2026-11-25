"""Copy the 18-19 Nov 2026 checks into data/processed/v2/tables/check_*.csv so that pipeline_v2.lock_results can lock them.

numpy/pandas only. Inputs are the outputs of the check scripts (run those first):
  experiments/stress_2026-11-18/res_scan.py           -> out/resolution_scan_by_seed.csv   (needs igraph, leidenalg, scikit-learn)
  experiments/stress_2026-11-18/partial_check.py      -> out/partial_subsets_<T>_<N>.csv   (needs igraph, leidenalg, scikit-learn)
  experiments/stress_2026-11-18/card_filter_check.py  -> out/card_filter_check.csv
  experiments/f6_checks_2026-11-18/f6_checks.py       -> out/increments.csv, out/models_quarterly.csv
  experiments/f6_checks_2026-11-18/f6_round2.py       -> out2/increments.csv, out2/models_quarterly.csv, out2/stock_level.csv
Sector stability and the sector distributions (check_sector_series.csv, check_sector_distributions.csv) are computed here from the locked tables sector_cohesion.csv and window_scalars.csv.
Usage (repo root): python experiments/stress_2026-11-18/to_tables.py"""
import math, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline_v2 import config as C
S = ROOT / "experiments/stress_2026-11-18/out"; F1 = ROOT / "experiments/f6_checks_2026-11-18/out"; F2 = ROOT / "experiments/f6_checks_2026-11-18/out2"; T = C.TAB


def nw_t(x, L=4):  # same as pipeline_v2.checks.nw_t (copied to keep this script free of scikit-learn)
    x = np.asarray(x, float); n = len(x); e = x - x.mean(); v = e @ e / n
    for l in range(1, L + 1): v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(v / n)


METRICS = {"cohesion": "internal edge share, Pearson", "market_dependence": "internal edge share, market-residual minus Pearson",
           "communities": "communities the sector is spread over, Pearson", "top_share": "share of the sector in its largest community, Pearson"}


def sector_metric_series():
    """One row per metric x sector x quarter: the per-quarter values behind the signature card (126-day, point-in-time labels)."""
    coh = pd.read_csv(T / "sector_cohesion.csv"); coh = coh[(coh.scheme == "pit") & (coh.horizon == C.CANONICAL)]
    p = coh[coh.layer == "pearson"].set_index(["sector", "quarter"]); r = coh[coh.layer == "resid"].set_index(["sector", "quarter"])
    parts = {"cohesion": p.ies, "market_dependence": (r.ies - p.ies).dropna(), "communities": p.k_comm, "top_share": p.top_share}
    out = [v.rename("value").reset_index().assign(metric=k) for k, v in parts.items()]
    return pd.concat(out)[["metric", "sector", "quarter", "value"]].sort_values(["metric", "sector", "quarter"], kind="stable").reset_index(drop=True)


def main():
    # 1. resolution scan: one row per quarter x layer x gamma x seed
    r = pd.read_csv(S / "resolution_scan_by_seed.csv", keep_default_na=False); r["layer"] = r.layer.replace({"null": "shuffled"})  # the pipeline calls the shuffled layer "null" in the .npz files
    r.to_csv(T / "check_resolution_scan.csv", index=False)
    # 2. partial layer on random stock subsets: one row per quarter x draw x layer, with window T and subset size N
    parts = []
    for f in sorted(S.glob("partial_subsets_*_*.csv")):
        if f.stem.endswith("summary"): continue
        _, _, h, n = f.stem.split("_"); d = pd.read_csv(f); d.insert(0, "N", int(n)); d.insert(0, "T", int(h)); parts.append(d)
    pd.concat(parts).to_csv(T / "check_partial_subsets.csv", index=False)
    # 3. sector cohesion under TMFG, MST and threshold (126-day Pearson, point-in-time labels)
    pd.read_csv(S / "card_filter_check.csv").to_csv(T / "check_card_filters.csv", index=False)
    # 4. sector stability: 63-day non-overlapping quarters; calm vs recession on 126-day (point-in-time labels)
    coh = pd.read_csv(T / "sector_cohesion.csv"); coh = coh[(coh.scheme == "pit") & coh.layer.isin(["pearson", "resid"])]
    lam = pd.read_csv(T / "window_scalars.csv"); lam = lam[lam.horizon == 63].set_index("quarter").lam1_share; rows = []
    for (layer, sec), g in coh[coh.horizon == 63].groupby(["layer", "sector"]):
        s = g.set_index("quarter").ies.sort_index(); h = coh[(coh.horizon == C.CANONICAL) & (coh.layer == layer) & (coh.sector == sec)]
        cr = h.quarter.isin(C.CRISIS_QUARTERS); l = lam.reindex(s.index)
        rows.append(dict(layer=layer, sector=sec, quarters_63=len(s), cv_63=s.std() / s.mean(), ac1_63=s.autocorr(1), rank_corr_lam1_63=s.rank().corr(l.rank()),
                         quarters_126=len(h), ies_126=h.ies.mean(), ies_calm_126=h.ies[~cr].mean(), ies_recession_126=h.ies[cr].mean(), recession_quarters_126=int(cr.sum())))
    pd.DataFrame(rows).to_csv(T / "check_sector_stability.csv", index=False)
    # 5. prediction: benchmark ladder, placebos and target definitions (126-day, market-residual communities)
    i1 = pd.read_csv(F1 / "increments.csv").assign(round=1); i2 = pd.read_csv(F2 / "increments.csv").assign(round=2)
    inc = pd.concat([i2, i1[~i1.increment.isin(i2.increment)]])[["increment", "round", "mean", "t_nw4", "nonoverlap_n", "t_nonoverlap", "share_pos"]]
    inc.to_csv(T / "check_predict_increments.csv", index=False)
    m1 = pd.read_csv(F1 / "models_quarterly.csv"); m2 = pd.read_csv(F2 / "models_quarterly.csv"); m2 = m2[[c for c in m2.columns if not c.startswith("cs_")]]
    m1[["quarter_t", "n_pairs"] + [c for c in m1.columns if c not in m2.columns]].merge(m2, on=["quarter_t", "n_pairs"]).to_csv(T / "check_predict_models.csv", index=False)
    # 6. stock level: next-quarter correlation with own sector / own community / host sector
    pd.read_csv(F2 / "stock_level.csv").to_csv(T / "check_stock_level.csv", index=False)
    # 7. exits (stocks leaving their sector's communities): dropped 20 Nov 2026; the inputs stay in experiments/f6_checks_2026-11-18/out2/exit_panel.csv
    # 8. distribution of each card metric over quarters, by sector (126-day, point-in-time labels); fig10 plots the same series
    D = sector_metric_series()
    D.to_csv(T / "check_sector_series.csv", index=False); rows = []
    for (metric, sec), g in D.groupby(["metric", "sector"], sort=False):
        x = g.value; cr = g.quarter.isin(C.CRISIS_QUARTERS)
        rows.append(dict(metric=metric, sector=sec, quarters=len(x), mean=x.mean(), median=x.median(), sd=x.std(), p05=x.quantile(0.05), p25=x.quantile(0.25),
                         p75=x.quantile(0.75), p95=x.quantile(0.95), min=x.min(), max=x.max(), median_calm=x[~cr].median(), median_recession=x[cr].median(), recession_quarters=int(cr.sum())))
    pd.DataFrame(rows).to_csv(T / "check_sector_distributions.csv", index=False)
    print("written:", ", ".join(sorted(p.name for p in T.glob("check_*.csv"))))


if __name__ == "__main__":
    main()
