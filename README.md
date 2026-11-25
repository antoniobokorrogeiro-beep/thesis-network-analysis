# thesis-network-analysis
Thesis code for S&amp;P 500 temporal network and community analysis

## v2 pipeline (November 2026)

`pipeline_v2/` supersedes the root-level stage scripts for all thesis results. The root scripts are kept unchanged for reference; their outputs (`data/processed/networks`, `outputs/figures`) are the old ticker-keyed universe and should not be cited.

- Universe: pivot on `entity_id`, split at vendor gaps, complete-case per rolling window, no forward-fill (`pipeline_v2/universe.py`, `configs/v2_label_overrides.csv`).
- Layers: Pearson, one-factor market-residual, Ledoit-Wolf partial, shuffled null; TMFG; 20 Leiden seeds; 63/126/252-day windows.
- Outputs: `data/processed/v2/` (networks, tables), `outputs/v2/figures/` (vector PDF), `RESULTS_LOCKED.md` (generated, do not edit by hand).
- Run order is at the end of `RESULTS_LOCKED.md`.
- Index membership: `pipeline_v2/membership.py` keeps only companies that were S&P 500 members at some point, using the dated history in `data/raw/sp500_membership/` (fja05680/sp500, MIT licence, retrieved 2026-11-16). Overrides: `configs/v2_membership_overrides.csv`. Audit trail: `data/processed/v2/membership_audit.csv`.
