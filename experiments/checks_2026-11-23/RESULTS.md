# Checks of 23 Nov 2026 (not yet in RESULTS_LOCKED.md)

Run in the cloud workspace on a copy of `data/processed/v2/networks/126`, `node_metadata.csv` and `pipeline_v2/`. No pipeline
code, config or locked table was changed. Scripts: `card_null.py`, `regimes.py`. 126-day windows, point-in-time labels,
best-modularity partition, 82 quarters.

## A. Label-shuffle null for the card (`card_null.csv`, `card_summary.csv`)
Sector labels permuted across the labelled stocks of each quarter, 1,000 times; network and partition fixed, sector sizes kept.

- Cohesion is far above what a random group of the same size keeps in every quarter for every sector except Telecommunication
  Services (0.807 of quarters above the 99th percentile) and Communication Services (0.960).
- Size-neutral cohesion, (share - null) / (1 - null), keeps the locked ranking: Energy 0.844, Utilities 0.819, Real Estate 0.756,
  Financials 0.604, Health Care 0.507, IT 0.504, Staples 0.469, Industrials 0.432, Cons. Discretionary 0.416, Materials 0.379,
  Telecom 0.243, Communication Services 0.224.
- Granularity is partly a size effect. A random group the size of Financials spans 14.0 communities; Financials spans 9.2 (ratio
  0.66). Ratio to null: Utilities 0.23, Energy 0.23, Real Estate 0.38, Materials 0.59, Financials 0.66, Telecom 0.69, IT 0.71,
  Comm. Services 0.72, Health Care 0.73, Staples 0.74, Industrials 0.76, Cons. Discretionary 0.80.
- Market effect (resid minus Pearson cohesion), Newey-West t (4 lags) and t on every 2nd quarter:
  negative and significant for Utilities (-0.073; -6.7, -6.2) and Energy (-0.038; -4.0, -3.4); positive and significant for
  Financials, Cons. Discretionary, Health Care, IT, Comm. Services, Industrials; not distinguishable from zero for Staples,
  Real Estate, Telecom; Materials 3.4 / 1.6. One-quarter null s.d. of the market effect is about 0.023 for every sector.

## B. Sector partners on point-in-time labels (`pair_mixing_pit_126.csv`, `regime_checks.csv`)
The locked section 5 uses today's labels. On the labels of each date:
- Within-sector lift, calm 9.125 vs recession 9.204 (block placebo p = 0.96); between-sector lift 0.478 vs 0.498 (p = 0.89).
  The locked "within falls from 8.06 to 7.02, between rises from 0.449 to 0.510" does not survive dated labels.
- 2 of 65 sector pairs have block-placebo p < 0.05 (about what chance gives): Consumer Staples - Health Care 0.57 to 1.05
  (p = 0.038) and one Telecom pair. Energy - Utilities p = 0.069, Health Care - Utilities p = 0.087.

## C. Recession block placebo (`regime_checks.csv`)
Observed recession-minus-calm difference ranked among every placement of a 6-quarter and a 2-quarter block (5,700 placements
for sectors present in all 82 quarters).
- Cohesion: no sector present throughout has p < 0.10. Health Care -0.105 (p = 0.46), Staples -0.088 (0.63), Utilities -0.081
  (0.11), Financials -0.004 (0.93). Real Estate -0.234 (p = 0.03, 33 placements, 2020 only); Telecom +0.264 (p = 0.02, 52
  placements, 8 stocks).
- Share in largest community: Utilities 0.920 to 0.829 (p = 0.007); Cons. Discretionary 0.264 to 0.405 (p = 0.006).

## D. Failed 2008 financials in the panel
In the panel until delisting: Lehman (to 2008-09-17), Bear Stearns (2008-05-30), Merrill Lynch (2008-12-31), Countrywide
(2008-06-30), National City (2008-12-31), Fannie Mae and Freddie Mac (2010-07-07), AIG, Citigroup, CIT, Ambac, Sovereign.
Missing from the vendor: Washington Mutual, Wachovia. A firm that delists inside a window is absent from that window
(Lehman is absent from the 2008Q3 and 2008Q4 networks, Bear Stearns from 2008Q2 on).
Data note: node 13815_0 (Countrywide, CFC) carries the name of a later ticker holder, "CONSOL COAL RESOURCES LP"; the
sector label (Financials) is right. Fix the name in node_metadata before quoting stock names.

## E. Strict-membership card (already run 22 Nov, `experiments/rerun_2026-11-22/out`)
467 stocks on average. Rank correlation with the locked card: cohesion 0.965 (Pearson), 0.986 (resid); share in largest
community 0.993 / 0.909; communities spanned 0.986 / 0.993.
