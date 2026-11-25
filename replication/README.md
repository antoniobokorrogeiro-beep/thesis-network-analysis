# Replication package: Industry Signatures in Stock-Market Networks

António Rogeiro, NOVA IMS master's thesis, 2026. This folder explains how to rebuild every number in the thesis from
the raw data. The code is the rest of this repository; the vendor price data are not included (see Data).

## Data

| Input | Source | In this repository |
|---|---|---|
| Daily total returns, tickers, names and GICS sector of US stocks, 2 Jan 2004 to 31 Dec 2024 | xfinlink (Python client `xfinlink==1.0.0`), batch calls per ticker, retrieved 22-29 June 2026; log of every request in `data/raw/fetch_log.csv` | No (licence) |
| Dated S&P 500 constituents since 1996 | github.com/fja05680/sp500 (MIT licence), retrieved 16 Nov 2026 | Yes, `data/raw/sp500_membership/` |
| GICS sub-industry by ticker | `data/raw/GICS_Master_list.csv`, corrected by `audit/subindustry_corrections.csv` | Yes |

The vendor export has one row per stock and day: `entity_id, ticker, entity_name, gics_sector, date, return_daily`.
Returns are the vendor's daily total returns (dividends included), used as delivered. With an xfinlink account the
export can be rebuilt from `data/raw/requested_tickers.csv`.

## From the export to the panel (`pipeline_v2/universe.py`, `pipeline_v2/membership.py`)

1. Pivot the returns on the vendor's `entity_id` (not on ticker, because tickers are reused).
2. Split an `entity_id` into segments wherever it has an interior gap longer than 20 trading days; each segment is a node.
3. Apply `audit/v2_label_overrides.csv`: drop segments that belong to other companies, relabel sectors set by hand, and
   keep earlier segments of the same issuer.
4. Mask the date ranges in `audit/v2_splice_drops.csv`, where the vendor joined two companies without a gap.
5. Keep a node only if one of its tickers is an S&P 500 member during its life (`member_direct`), or if an override in
   `audit/v2_membership_overrides.csv` says so and the membership file supports it (the build stops otherwise).
   Every decision is a row of `audit/membership_audit.csv` (963 nodes, 876 kept).
6. Sectors at each date: Real Estate nodes are Financials before 2016Q3; Communication Services nodes take their earlier
   sector before 2018Q4; the 18 nodes moved in March 2023 keep their earlier sector before 2023Q1
   (`experiments/fixes_2026-11-24/common.py`, `pit_labels_2023`).
7. A node enters a window only if it has a return on every day of the window. Nothing is filled or imputed.

## Run order

```
pip install -r replication/requirements.txt
python -m pipeline_v2.universe
python -m pipeline_v2.networks 0 1            # resumable; <worker> <n_workers> to parallelise
for h in 63 126 252; do python -m pipeline_v2.metrics $h; done; python -m pipeline_v2.metrics merge
for h in 63 126 252; do python -m pipeline_v2.predict $h; done; python -m pipeline_v2.predict merge
python -m pipeline_v2.nullchecks; python -m pipeline_v2.events
python -m pipeline_v2.robust_pit 0 1; python -m pipeline_v2.robust_pit merge
python -m pipeline_v2.snapshots; python -m pipeline_v2.extensions run 0 1; python -m pipeline_v2.extensions summary
python -m pipeline_v2.checks; python -m pipeline_v2.industries
python -m pipeline_v2.lock_results            # writes RESULTS_LOCKED.md
# 2023 labels, corrected sub-industries and extra networks (scripts s1-s9), then tables and figures of the thesis
cd experiments/fixes_2026-11-24 && for s in s1_alignment s2_card s3_regimes s4_industries s5_predict s6_ladder s9_networks; do python $s.py ...; done
python experiments/fixes_2026-11-24/regen_tables_2023.py <thesis>/tables; python experiments/fixes_2026-11-24/regen_figures_2023.py
# review analyses (degree null, strict members, baseline, intervals) and their tables
cd experiments/review_2026-11-25 && python r1_strict_networks.py 0 1 && python r2_card.py 0 1 main && python r2_card.py 0 1 strict \
  && python r3_baseline.py 0 1 && python s_card_summary.py && python s_baseline_profiles.py && python r4_inference.py \
  && python r5_tables.py && python r6_strict_forecast.py 0 1 && python r7_tables.py
```

Each script's header gives its exact arguments. Results of each stage are summarised in `RESULTS_LOCKED.md`,
`experiments/fixes_2026-11-24/RESULTS_FIXES.md` and `experiments/review_2026-11-25/RESULTS_REVIEW.md`.

## Check one quarter

```
python replication/rebuild_quarter.py 2017Q4
```

rebuilds the 126-day Pearson and market-residual networks of one quarter from the panel and compares them with the
stored ones. On the author's machine (25 Nov 2026) it gives 648 stocks, 1,938 edges in each layer, edges and all 20
Leiden partitions identical to the stored network, and AMI with the labels in force of 0.4254 (Pearson) and 0.4215
(market-residual), the 2017Q4 values in the thesis.

## Where each result comes from

| Thesis | Script | Output |
|---|---|---|
| Table 3.1, Tables A.1-A.7 | pipeline_v2.metrics, extensions, robust_pit; fixes s1, s9 | data/processed/v2/tables_2023 |
| Figure 4.3, Table A.8, card | fixes s2_card.py, regen_figures_2023.py | out/card_pit2023.csv |
| Degree null, strict members, baseline, profiles | review r1-r3, s_card_summary, s_baseline_profiles | out/card_summary.csv, baseline_summary.csv, profiles.csv |
| Recession tests and intervals | fixes s3_regimes.py, review r4_inference.py | out/regime_checks_pit2023.csv, recession_intervals.csv |
| Reclassification tests and intervals | pipeline_v2.events, review r4_inference.py | event_tests.csv, out/event_intervals.csv |
| Forecast (Table 4.1, A.25-A.29) | fixes s5_predict.py, s6_ladder.py; review r6 | out/ladder_summary_2023.csv, strict_ladder_summary.csv |
