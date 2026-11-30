# Industry Signatures in Stock-Market Networks

Code for the master's thesis of António Rogeiro (NOVA IMS, 2026). It builds quarterly filtered networks (TMFG) of
S&P 500 stocks from 2004 to 2024, detects their communities (Leiden) and compares them with the GICS sectors in force
at each date, sector by sector.

## Layout

| Folder | Content |
|---|---|
| `pipeline_v2/` | panel, networks, communities and the main measures (run as `python -m pipeline_v2.<stage>`) |
| `temporal_sp500_tmfg.py`, `src/figure_style.py` | the TMFG builder called by `pipeline_v2/networks.py`, and the sector colours of the figures |
| `analysis/labels_2023/` | the analyses of the thesis with the 2023 GICS revision in the point-in-time labels, and the figure and table scripts |
| `analysis/robustness/` | members-only universe, degree-preserving null, mean-correlation baseline, profiles, recession intervals |
| `analysis/event_intervals/` | placebo intervals for the reclassification events, final figure labels |
| `analysis/checks/`, `analysis/forecast_checks/` | resolution, partial-layer and filter checks; checks of the persistence regressions |
| `analysis/illustrations/` | the ten-stock filter illustration (Figure 3.2) |
| `tools/make_tables.py` | LaTeX tables from the generated results file |
| `replication/` | replication guide, audit tables, one-quarter rebuild check |
| `configs/` | hand decisions read by the pipeline (label overrides, membership overrides, splice masks) |
| `data/raw/` | public inputs only: S&P 500 membership history, list of requested tickers, request log |

## Reproducing the thesis

Start with `replication/README.md`. It gives the requirements, the run order and, for every table and figure of the
thesis, the script that writes it. `DATA_AVAILABILITY.md` has the data statement. The data are in the data pack submitted with the thesis
(`thesis_data_pack_2026-11-30.zip`), which has the same layout; unpacked at the repository root, every step runs.

`RESULTS_LOCKED.md` and `analysis/labels_2023/RESULTS_2023_TABLES.md` are generated files that list every number.
