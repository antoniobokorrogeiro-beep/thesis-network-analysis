# Replication package: Industry Signatures in Stock-Market Networks

António Rogeiro, NOVA IMS master's thesis, 2026. This folder explains how every table and figure of the thesis
(submitted version, 30 November 2026) is produced, which data it needs, and in which order to run the code. The code is the rest
of this repository.

- **Code**: this repository (`pipeline_v2/`, `analysis/`, `tools/`).
- **Data**: the data pack submitted with the thesis (`thesis_data_pack_2026-11-30.zip`), in the same folder layout: the vendor export,
  the cleaned return panel, the networks, the result tables and the figures (see "Data availability" below).

## Data availability

The daily stock returns come from a commercial data vendor (xfinlink, Python client `xfinlink==1.0.0`). The vendor
export is in the data pack (`data/raw/all_price_chunks_and_rescue.csv`), together with the list of every ticker
requested and the result of each request (`data/raw/requested_tickers.csv`, `data/raw/fetch_log.csv`). The pack also
holds everything computed from the returns: the cleaned panel, the 984 quarterly networks (edge lists, edge weights
and the 20 community partitions of each), all result tables behind the thesis numbers, the sector and membership
decisions for each stock, and the figure files. The S&P 500 membership history comes from github.com/fja05680/sp500
(MIT licence) and is included.

| Input | Source | Shared |
|---|---|---|
| Daily total returns, tickers, names and GICS sector of US stocks, 2 Jan 2004 to 31 Dec 2024 | xfinlink, one request per ticker, retrieved 22-29 June 2026 | Yes, `data/raw/all_price_chunks_and_rescue.csv`; request list and log: `data/raw/requested_tickers.csv`, `data/raw/fetch_log.csv` |
| Quarterly total debt and total assets (read by one pipeline stage, not used in the thesis) | xfinlink, one request per ticker | Yes, `data/raw/quarterly_total_debt_total_assets_2004_2024_requested_ticker_safe_raw.csv` |
| Dated S&P 500 constituents since 1996 | github.com/fja05680/sp500 (MIT), retrieved 16 Nov 2026 | Yes, `data/raw/sp500_membership/` |
| GICS sub-industry by ticker | `data/raw/GICS_Master_list.csv`, corrected by `replication/audit/subindustry_corrections.csv` | Yes |
| Hand decisions (splits, sector labels, membership) | this work | Yes, `replication/audit/` and `configs/` |
| Cleaned panel, networks, result tables, figures | this work | Yes, `data/processed/`, `analysis/*/out*/`, `outputs/v2/` |

The vendor export has one row per stock and day: `entity_id, ticker, entity_name, gics_sector, date, return_daily`.
Returns are the vendor's daily total returns (dividends included), used as delivered.

**Retrieval by ticker.** The returns were requested ticker by ticker. Each returned row carries the vendor's
`entity_id`, but because the request was made by ticker, the history stored under one `entity_id` can contain more
than one company when a ticker was used by different companies over time. Steps 2 to 4 below separate these
histories, and every decision is listed in `replication/audit/`.

## From the export to the panel (`pipeline_v2/universe.py`, `pipeline_v2/membership.py`)

1. Pivot the returns on `entity_id`.
2. Split an `entity_id` into segments wherever it has an interior gap longer than 20 trading days; each segment is a node.
3. Apply `audit/v2_label_overrides.csv`: drop segments that belong to other companies, set sectors by hand where the
   export has none, and keep earlier segments of the same issuer.
4. Mask the date ranges in `audit/v2_splice_drops.csv`, where one history continues into another company's with no
   gap (found by a hand review of every within-node ticker change).
5. Keep a node only if one of its tickers is an S&P 500 member during its life, or if an override in
   `audit/v2_membership_overrides.csv` says so and the membership file supports it (the build stops otherwise).
   Every decision is a row of `audit/membership_audit.csv` (963 nodes, 876 kept).
6. Sectors at each date: Real Estate nodes are Financials before 2016Q3; Communication Services nodes take their
   earlier sector before 2018Q4; the 18 nodes moved in March 2023 keep their earlier sector before 2023Q1
   (`analysis/labels_2023/common.py`, `pit_labels_2023`).
7. A node enters a window only if it has a return on every day of the window. Nothing is filled or imputed.

## Requirements

Python 3.10. `pip install -r replication/requirements.txt` (numpy, pandas, scipy, scikit-learn, python-igraph,
leidenalg, networkx, matplotlib). The network stage takes several core-hours; the
scripts take `<worker> <n_workers>` arguments to run in parallel and resume where they stopped.

## Run order

With the data pack unpacked at the repository root, every step runs. Steps 1 to 3 rebuild the panel, the networks and
the results; steps 4 and 5 (tables and figures) read only the stored results and run in minutes.

Some stages produce out-of-sample forecast results that the submitted thesis does not report (`pipeline_v2/predict.py`,
`analysis/labels_2023/s5_predict.py` and `s6_ladder.py`, `analysis/robustness/r6_strict_forecast.py`,
`analysis/forecast_checks/`, figure `fig06_predictive_baseline`). They are kept because `pipeline_v2/lock_results.py`
reads their tables when it writes the results file, whose section 6d holds the next-quarter correlations of Table A.22.

```
# 1. panel and networks (needs the vendor export)
python -m pipeline_v2.universe
python -m pipeline_v2.networks 0 1
# 2. locked analyses (writes data/processed/v2/tables and RESULTS_LOCKED.md)
for h in 63 126 252; do python -m pipeline_v2.metrics $h; done; python -m pipeline_v2.metrics merge
for h in 63 126 252; do python -m pipeline_v2.predict $h; done; python -m pipeline_v2.predict merge
python -m pipeline_v2.nullchecks; python -m pipeline_v2.events
python -m pipeline_v2.robust_pit 0 1; python -m pipeline_v2.robust_pit merge
python -m pipeline_v2.snapshots; python -m pipeline_v2.extensions run 0 1; python -m pipeline_v2.extensions summary
python -m pipeline_v2.checks; python -m pipeline_v2.industries
python analysis/checks/card_filter_check.py; python analysis/checks/to_tables.py
python -m pipeline_v2.lock_results
# 3. 2023 GICS labels and corrected sub-industries (writes data/processed/v2/tables_2023 and analysis/labels_2023/out)
cd analysis/labels_2023
for s in s1_alignment s2_card s3_regimes s4_industries s5_predict s6_ladder s9_networks; do python $s.py <args>; done   # worker arguments: see each script header
for s in s2_summary s4_summary s5_summary s6_summary s9_summary; do python $s.py; done
cd ../robustness
python r1_strict_networks.py 0 1 && python r2_card.py 0 1 main && python r2_card.py 0 1 strict && python r3_baseline.py 0 1
python s_card_summary.py && python s_baseline_profiles.py && python r4_inference.py && python r6_strict_forecast.py 0 1
cd ../..
# 4. tables of the thesis (LaTeX, into <thesis>/tables)
python analysis/labels_2023/p23.py pipeline_v2.lock_results   # 2023-label version; keep it as analysis/labels_2023/RESULTS_2023_TABLES.md
python tools/make_tables.py analysis/labels_2023/RESULTS_2023_TABLES.md
python analysis/labels_2023/regen_tables_2023.py <thesis>/tables
python analysis/robustness/r5_tables.py; python analysis/robustness/r7_tables.py
python analysis/event_intervals/r8_event_placebo_intervals.py   # Table A.26
# 5. figures of the thesis (into outputs/v2/figures_2023)
python analysis/labels_2023/fig_schematics_2023.py
python analysis/labels_2023/regen_figures_2023.py
python analysis/event_intervals/regen_figures_v5.py 2 3 4 5b 7 10   # final labels
```

Each script's header gives its exact arguments. `p23.py pipeline_v2.lock_results` writes `RESULTS_LOCKED.md` at the
repository root, so copy the 20 Nov file aside first and move the new one to
`analysis/labels_2023/RESULTS_2023_TABLES.md`. Results of each stage are summarised in `RESULTS_LOCKED.md` and `analysis/labels_2023/RESULTS_2023_TABLES.md`.

## Check one quarter

```
python replication/rebuild_quarter.py 2017Q4
```

rebuilds the 126-day Pearson and market-residual networks of one quarter from the panel and compares them with the
stored ones. On the author's machine (25 Nov 2026) it gives 648 stocks, 1,938 edges in each layer, edges and all 20
Leiden partitions identical to the stored network, and AMI with the labels in force of 0.4254 (Pearson) and 0.4215
(market-residual), the 2017Q4 values in the thesis. Without the vendor data, the stored network can still be read and
its AMI recomputed from `data/processed/v2/networks/126/2017Q4.npz` and `node_metadata.csv`.

## Where each result comes from

Numbering follows the submitted thesis (30 November 2026). `tools/make_tables.py` writes LaTeX from the markdown tables of
`analysis/labels_2023/RESULTS_2023_TABLES.md` and copies every cell as text. CSV names without a folder are in
`data/processed/v2/tables_2023/`.

### Tables

| Thesis | LaTeX file | Written by | Note |
|---|---|---|---|
| Table 3.1 | (typed in chapter 3) | values from RESULTS_2023_TABLES.md |  |
| Table A.1 | tab_ami.tex | tools/make_tables.py |  |
| Table A.2 | tab_filters.tex | tools/make_tables.py | row "Modes 2-10 only" added by hand from labels_2023/out/s9_variants.csv |
| Table A.3 | tab_profile.tex | tools/make_tables.py |  |
| Table A.4 | tab_check_resolution.tex | tools/make_tables.py |  |
| Table A.5 | tab_rmt.tex | tools/make_tables.py |  |
| Table A.6 | tab_check_partial_subsets.tex | tools/make_tables.py |  |
| Table A.7 | tab_strict.tex | tools/make_tables.py |  |
| Table A.8 | tab_card.tex | analysis/labels_2023/regen_tables_2023.py | Lift column removed by hand (30 Nov); the Cond. and $L_s$ columns merged earlier were removed too |
| Table A.9 | tab_card_checks.tex | analysis/robustness/r7_tables.py |  |
| Table A.10 | tab_baseline.tex | analysis/robustness/r7_tables.py |  |
| Table A.11 | tab_profiles.tex | analysis/robustness/r7_tables.py | column "Above null P99" added by hand from labels_2023/out/card_pit2023.csv (share of quarters with pearson_ies > pearson_ies_p99) |
| Table A.12 | tab_betas.tex | analysis/robustness/r7_tables.py |  |
| Table A.13 | tab_cohesion_resid.tex | tools/make_tables.py | Lift, Conductance and $L_{s,t}$ columns removed by hand (30 Nov) |
| Table A.14 | tab_check_card_filters.tex | tools/make_tables.py | rank-correlation row added by hand from RESULTS_2023_TABLES.md section 3f |
| Table A.15 | tab_recession.tex | analysis/labels_2023/regen_tables_2023.py |  |
| Table A.16 | tab_rec_intervals.tex | analysis/robustness/r7_tables.py |  |
| Table A.17 | tab_check_stability.tex | analysis/robustness/r7_tables.py |  |
| Table A.18 | tab_regime.tex | tools/make_tables.py |  |
| Table A.19 | tab_selected_quarters.tex | tools/make_tables.py | row 2023Q2 and column "Mean correlation" added by hand from tables_2023/ami_by_seed_126.csv (pit) and window_scalars.csv |
| Table A.20 | tab_subindustry.tex | tools/make_tables.py | Lift column removed by hand (30 Nov) |
| Table A.21 | tab_tree_cross.tex | tools/make_tables.py |  |
| Table A.22 | tab_check_stock_level.tex | tools/make_tables.py |  |
| Table A.23 | tab_event_alignment.tex | tools/make_tables.py |  |
| Table A.24 | tab_placebo.tex | tools/make_tables.py | the two RE--Financials mixing rows removed by hand (30 Nov); series labels "cohesion" renamed "IES" by hand |
| Table A.25 | tab_event_cohesion.tex | tools/make_tables.py | lift and $L$ columns removed by hand (30 Nov) |
| Table A.26 | tab_event_intervals.tex | analysis/event_intervals/r8_event_placebo_intervals.py | last two generated columns (Welch p, BH q) removed by hand; series labels "cohesion" renamed "IES" by hand |
| Table B.1 | tab_coverage_company.tex | by hand from analysis/labels_2023/out/coverage_by_sector.csv (s8_missing_audit.py) | |

Check (30 Nov 2026): run from this layout, the scripts above reproduce 16 of the 26 generated table files of the thesis
cell for cell. The other ten (A.2, A.8, A.11, A.13, A.14, A.19, A.20, A.24, A.25, A.26) were edited by hand after generation as noted, and Table B.1 was written by hand.
The scripts also write `tab_position.tex` and `tab_mixing_pit.tex`, which the submitted thesis does not use.
Tables A.9 to A.12 and A.16 read `analysis/robustness/out/card_main.csv`; on 30 Nov its worker-0 part was rerun with
`analysis/robustness/r2_card_rerun.py` (same seeds) because the 25 Nov part lacked 2022Q3, 2023Q3 and 2024Q3.

### Figures

`regen_figures` is `analysis/labels_2023/regen_figures_2023.py`, restyled for the final text by
`analysis/event_intervals/regen_figures_v5.py` (same data and code, wording of labels only).

| Thesis | File | Script | Values |
|---|---|---|---|
| Figure 3.1 | fig02_spectral_layers | analysis/labels_2023/fig_schematics_2023.py | schematic |
| Figure 3.2 | fig_lit_filters | analysis/illustrations/fig_lit_filters.py | ten stocks, 126 days to 29 Dec 2017 |
| Figure 4.1 | fig02_ami_trajectories | regen_figures (fig 2) | AMI per quarter (ami_by_seed*.csv) |
| Figure 4.2 | fig07_filters_and_modes | regen_figures (fig 7) | ext_summary.csv, rmt_spectrum.csv, labels_2023/out/s9_variants.csv |
| Figure 4.3 | fig03_sector_cohesion_interaction | regen_figures (fig 3) | card_null.csv, card_summary.csv, labels_2023/out/card_pit2023.csv |
| Figure 4.4 | fig08_subindustries | regen_figures (fig 8) | sector_cohesion.csv, subindustry_cohesion.csv, stock_misfits.csv |
| Figure 4.5 and A.4 | fig05b_sector_community_matrix | regen_figures (fig 5b) | snapshot_nodes.csv |
| Figure 4.6 | fig04_event_studies | regen_figures (fig 4) | event_tests.csv, event_trajectories.csv, taxonomy_anticipation.csv; the p labels come from analysis/event_intervals/out/event_placebo_intervals.csv (regen_figures_v5.py) |
| Figure A.1 | fig10_sector_distributions | regen_figures (fig 10) | check_sector_distributions.csv, check_sector_series.csv |
| Figure A.2 | fig03_regime_timeline | analysis/labels_2023/fig_schematics_2023.py | NBER recession and GICS revision dates |
| Figure A.3 | fig05a_network_snapshots | regen_figures (fig 5a) | snapshot_nodes.csv, snapshot_edges.csv |
| Figure A.5 | fig09_industry_tree | regen_figures (fig 9, pipeline_v2/tree.py) | labels_2023/out/subind_comembership_2023*.csv |

## Audit files (`replication/audit/`)

| File | What it records |
|---|---|
| v2_label_overrides.csv | segments dropped as other companies, sectors set by hand, segments kept as the same issuer |
| v2_splice_drops.csv | 31 date masks where one history continues into another company's with no gap |
| v2_membership_overrides.csv | membership decisions not matched directly by ticker, each with its evidence |
| membership_audit.csv | the decision for every one of the 963 nodes |
| subindustry_corrections.csv, company_name_fixes.csv | corrected GICS sub-industries and company names |
