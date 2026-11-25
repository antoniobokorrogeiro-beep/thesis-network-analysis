# Examiner-risk checks, 18 Nov 2026

**Locked on 19 Nov 2026 with Antonio's go-ahead:** `to_tables.py` copies these outputs into `data/processed/v2/tables/check_*.csv` and `RESULTS_LOCKED.md` now reports them in sections 2g (resolution), 2h (partial subsets), 3e (sector stability), 3f (card under MST and threshold) and 6c to 6e (prediction ladder, stock level, exits). Quote the locked file, not this note.

Run in the cloud on copies of the Mac's files (the device shell has no igraph). Inputs: `data/processed/v2/networks/126/*.npz`,
`returns_by_node.pkl`, `node_metadata.csv`, existing tables. Point-in-time GICS labels throughout (`universe.pit_labels`).

## 1. Leiden resolution scan (`res_scan.py`, 126-day, 82 quarters, 10 seeds per gamma)

RBConfiguration partition (gamma = 1 is the modularity used in the pipeline). Means over quarters of seed means.

| layer | gamma | communities | AMI | NMI | ARI |
|---|---|---|---|---|---|
| Pearson | 0.5 | 9.8 | 0.355 | 0.375 | 0.212 |
| Pearson | 0.75 | 11.9 | 0.362 | 0.386 | 0.216 |
| Pearson | 1 | 13.9 | 0.367 | 0.394 | 0.216 |
| Pearson | 1.5 | 17.2 | 0.370 | 0.402 | 0.212 |
| Pearson | 2 | 20.0 | 0.369 | 0.406 | 0.204 |
| Pearson | 3 | 25.3 | 0.366 | 0.412 | 0.187 |
| Market-residual | 0.5 | 11.1 | 0.367 | 0.389 | 0.242 |
| Market-residual | 0.75 | 13.4 | 0.375 | 0.400 | 0.239 |
| Market-residual | 1 | 15.2 | 0.378 | 0.407 | 0.235 |
| Market-residual | 1.5 | 18.5 | 0.382 | 0.415 | 0.226 |
| Market-residual | 2 | 21.6 | 0.381 | 0.420 | 0.215 |
| Market-residual | 3 | 26.6 | 0.378 | 0.425 | 0.192 |
| Shuffled null | 0.5 to 3 | 10.9 to 27.9 | 0.000 | 0.034 to 0.079 | 0.000 |

- gamma = 1 reproduces the locked values exactly (AMI 0.367 / 0.378; 13.9 / 15.2 communities).
- AMI moves by at most 0.015 while the number of communities goes from 10 to 25.
- Residual minus Pearson AMI is +0.011 to +0.013 at every gamma (residual higher in 57-68% of quarters).
- NMI rises with the number of communities even on the shuffled null (0.034 to 0.079): the reason to report AMI, not NMI.

## 2. Partial layer with fewer stocks than days (`partial_check.py`)

Random subsets of N stocks per quarter-end window (4 draws, 5 Leiden seeds), same TMFG and Leiden code as the pipeline.
`partial_lw` = Ledoit-Wolf partial (as in the pipeline); `partial_sample` = plain inverse of the sample covariance.

| window T | stocks N | N/T | AMI Pearson | AMI residual | AMI LW partial | AMI sample partial | LW partial / Pearson (median) |
|---|---|---|---|---|---|---|---|
| 252 | 50 | 0.20 | 0.257 | 0.304 | 0.219 | 0.161 | 0.85 |
| 252 | 100 | 0.40 | 0.316 | 0.362 | 0.171 | 0.098 | 0.55 |
| 126 | 100 | 0.79 | 0.273 | 0.296 | 0.111 | 0.020 | 0.41 |
| 252 | 200 | 0.79 | 0.367 | 0.417 | 0.099 | 0.020 | 0.26 |
| full panel (locked) | 600-690 | 2.6 (252 d) | 0.424 | 0.470 | 0.056 | n/a | 0.13 |

- Same N (100), worse N/T (0.40 to 0.79): ratio 0.55 to 0.41. Estimation noise matters.
- Same N/T (0.79), more stocks (100 to 200): ratio 0.41 to 0.26. Conditioning on more same-sector peers matters too:
  peers absorb the shared sector factor, so a pair's partial correlation keeps only what links it beyond its peers.
- Conclusion: the full-panel partial AMI (0.054) does not show that conditional dependence lacks industry structure.
  It shows that partial correlation, conditioned on ~650 stocks, measures something narrower than co-movement.

## 3. Sector dynamics for the signature card (`out/signature_dynamics.csv`)

From existing tables. cv63 / ac1_63 = coefficient of variation / lag-1 autocorrelation of internal edge share over 63-day
(non-overlapping) quarters; rho_lam = rank correlation of that series with the largest-eigenvalue share; calm126 / crisis126 =
mean 126-day internal edge share outside / inside the 8 NBER quarters (Real Estate crisis = 2020 only).

Market dependence (from locked section 3): change in internal edge share from Pearson to residual. Only Utilities (-0.073)
and Energy (-0.038) lose; Consumer Staples gains least (+0.015). These are the three sectors whose mean beta is furthest
from 1 (Utilities 0.55, Staples 0.58, Energy 1.23; `sector_beta.csv`).

Crisis (Pearson, calm to crisis): Health Care 0.572 to 0.468, Consumer Staples 0.511 to 0.423, Utilities 0.836 to 0.754,
Materials 0.417 to 0.355; Financials 0.674 to 0.670 and IT 0.571 to 0.562 barely move.
Stability: Financials cv 0.100 (steadiest), Utilities 0.115, Energy 0.145; Consumer Staples 0.454 with ac1 0.72; Health Care 0.344.

## 4. Prediction wording (no new run; numbers from `experiments/f6_checks_2026-11-18/RESULTS.md`)

Communities add 0.0253 R2 over the same-sector dummy, 0.0143 over the sector-pair average, 0.0041 over sector + past
correlation, and 0.0010 over everything (t 6.9 to 9.9, positive in 85% of quarters). A within-sector membership shuffle keeps
0.0169 of the 0.0253, so about two thirds of the headline gain is sector-level information.
