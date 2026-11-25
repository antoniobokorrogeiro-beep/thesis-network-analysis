# Review analyses, 25 Nov 2026 (Step 2 of the revision plan)

Scripts r1–r6 in this folder, run on the device VM against the locked v2 networks with the 2023-aware labels and
corrected sub-industries of experiments/fixes_2026-11-24 (common.py). No pipeline_v2 file, config or locked table changed.
Outputs in out/. Numbers below are means over quarters (126-day, Pearson layer unless stated). Card values here are
re-estimated with fresh permutation seeds, so they can differ from the thesis tables in the third decimal.

## 1. Point-in-time universe (supervisor 1) — r1, r2, r6
Strict networks: only nodes that are index members on the window's last day (same rule as pipeline_v2/robust_pit.py), 82 quarters.
- Size-neutral cohesion ranking, ever-member vs strict: Spearman 0.993. Market effect ranking: 0.951.
  Energy 0.842 / 0.834, Utilities 0.820 / 0.828, Real Estate 0.757 / 0.772, Financials 0.621 / 0.624, Comm. Services 0.229 / 0.230.
- Forecast ladder, strict members (80 targets, ~108,000 pairs per quarter):
  communities over sector 0.0279 (t_NW 9.2; thesis 0.0246); over sector + past correlation 0.0037 (0.0040);
  over the full benchmark (GSBL3) 0.0009 (t_NW 8.5, positive in 86% of quarters; thesis 0.0009).
  Benchmark R2 is higher on strict members (sector alone 0.067 vs 0.051; full 0.211 vs 0.178).
Conclusion: the signature-card ranking and the forecast result hold on point-in-time constituents.

## 2. Degree-preserving null (supervisor 3) — r2
Labels permuted only within deciles of TMFG degree, 1,000 permutations per quarter.
- Size-neutral cohesion under the degree null vs the label null: Spearman 1.000 across sectors; largest difference 0.018 (Financials 0.603 vs 0.621).
- Null means differ more than the scaled scores: the degree null raises the random-group IES for high-degree sectors
  (Financials 0.163 -> 0.197) and lowers it for low-degree ones (Comm. Services 0.040 -> 0.024).
Which null each card feature uses (for the methods text):
  cohesion (IES*) — label permutation (degree version as a check); granularity (communities spanned, largest share) — compared with
  the label-permutation mean, not rescaled; market effect — raw difference of two IES, no null, tested with Newey–West;
  composition — no null (descriptive). Only cohesion is "size-neutral".

## 3. Non-network baseline (reviewer) — r3
Mean within-sector correlation, and the excess (within - all pairs)/(1 - all pairs).
- Rank correlation with size-neutral cohesion: 0.69 (Pearson correlation), pooled sector-quarter correlation 0.68.
- Where they disagree: Health Care and Consumer Staples have no excess raw correlation (-0.006, -0.012) but size-neutral
  cohesion of about 0.50. Low-beta sectors have low raw correlations with everyone; the network keeps their strongest
  links inside the sector anyway. Materials and Industrials have higher excess correlation (0.18, 0.17) than IT (0.10) but lower cohesion.
- The baseline has no counterpart to granularity: Financials has the 4th-highest excess correlation but only 34% of its
  stocks in one community.
- The sector-pair average past correlation (GB in the forecast ladder) is this baseline at pair level; communities add
  0.0136 over it, and the within-sector shuffle placebo shows that gain disappears (-0.0001) once the baseline is in.

## 4. Profile cut-offs (reviewer: violates requirement iv) — s_baseline_profiles.py
Share of quarters in each profile under the thesis rule, and block-bootstrap 95% CI of mean IES* (blocks of 4 quarters):
  Energy block 83% [0.80, 0.87]; Utilities block 91% [0.79, 0.85]; Real Estate block 58% [0.71, 0.81];
  Financials split 99% [0.59, 0.65]; Health Care split 65% [0.43, 0.58]; IT split 86% [0.46, 0.53]; Staples split 60% [0.39, 0.56];
  Cons. Discretionary split 68% [0.40, 0.48]; Industrials split 61% [0.41, 0.47]; Materials loose 61% / split 39% [0.35, 0.41];
  Telecom loose 79% [0.19, 0.31]; Comm. Services loose 100% [0.18, 0.26].
Gaps between consecutive sector means: largest are Real Estate -> Financials 0.136, Materials -> Telecom 0.135, Financials -> Health Care 0.119;
Industrials -> Materials only 0.059. A gap rule (cut at the two largest gaps) gives blocks {Energy, Utilities, Real Estate},
middle {Financials ... Materials}, loose {Telecom, Comm. Services}: Materials moves to the middle group.

## 5. Intervals and equivalence (both reviewers) — r4
Recession minus calm, IES, 90% interval from the inverted block placebo (= TOST at 5%):
  bounds below 0.10 only for Financials (0.084); 0.10–0.12 for Cons. Discretionary, Industrials, Energy, IT; 0.15–0.31 for
  Materials, Utilities, Comm. Services, Health Care, Staples; Real Estate [-0.34, -0.05] (excludes 0, two quarters, not BH-significant);
  Telecom [0.06, 0.40]. => "rules out effects larger than 0.10" is not true for recessions.
Reclassifications (63-day, 8+8 quarters, 90% Welch interval for the change in cohesion):
  2016 Real Estate: -0.018 [-0.073, 0.037] Pearson, -0.029 [-0.093, 0.035] residual -> rules out changes larger than about 0.07–0.09.
  2018 Comm. Services: -0.049 [-0.138, 0.040] Pearson, -0.002 [-0.070, 0.066] residual -> about 0.07–0.14.
Re-dated to the announcements (10 Nov 2014 -> 2014Q4; 15 Nov 2017 -> 2017Q4):
  Real Estate +0.051 [-0.054, 0.155] (p 0.39); Comm. Services +0.051 [-0.035, 0.136] (p 0.32). No treated series survives BH.
  The placebo sectors move: Energy +0.202 after 2014Q4 (p 0.003, BH 0.034; the 2014 oil price collapse falls in the same quarter),
  and Utilities -0.087 at the 2016 implementation (residual, BH 0.017). The event test therefore also picks up sector shocks
  unrelated to labels.

## 6. Filter robustness (reviewer) — r5
From the published Table A.11 (2023 labels): Spearman of sector IES, TMFG vs MST 0.986, TMFG vs threshold 0.734;
largest-community share 0.881 and 0.706. Telecom moves from 12th (TMFG) to 5th (threshold). The 0.965 in Chapter 4
is the MST value under pre-2023 labels (check_card_filters.csv). Median quarterly rank correlation: MST 0.94, threshold 0.73.

## 7. Betas (source of "1.24 and 0.54") — r5, out/sector_betas.csv
Calm-quarter mean beta: Utilities 0.54, Consumer Staples 0.58, Energy 1.24, Health Care 0.83, Materials 1.15, IT 1.15, ...
The text claim "furthest from one of any sector" is wrong: Staples (0.58) is second, Energy third. Staples has a low beta
but a positive market effect (+0.015), so distance of beta from 1 does not by itself explain the negative market effect.

## 8. Checks
- Co-membership P(A,B): min 0.000, max 0.999 over all sub-industry pairs and layers. No value above 1; the 1.457 reported
  by one reviewer is 0.457 in the PDF.
- Table A.14: CV and lag-1 autocorrelation are 63-day; the calm/recession columns are 126-day and duplicate Table A.13.
  The "Stability CV" column of Table A.8 is the same 63-day CV.

## 9. Forecast procedure (for the methods text, from s6_ladder.py)
For each pair of consecutive quarters (t, t+1): predictors use the 126-day window ending at t; the target is the
market-residual correlation over the trading days of quarter t+1 only. Coefficients are fitted by OLS on all pairs of the
previous step (predictors at t-1, target over quarter t, both known at t) and applied to the pairs at t. Out-of-sample
R2 for quarter t+1 = 1 - sum (y - yhat)^2 / sum (y - ybar_prev)^2, where ybar_prev is the previous target's mean.
Reported R2 = mean over the 80 target quarters; gain = per-quarter difference with and without communities. Inference
treats the 80 quarterly gains as the observations (so the dependence among ~210,000 pairs within a quarter does not inflate
t): Newey–West with 4 lags, and a t-test on every second quarter, whose predictor windows do not overlap.

## 10. Applied to the thesis (thesis_novaims_v4, 25 Nov 2026)
- r7_tables.py writes tab_card_checks, tab_baseline, tab_profiles, tab_rec_intervals, tab_event_intervals, tab_betas,
  tab_strict_forecast and a 63-day-only tab_check_stability into thesis_novaims_v4/tables; it also gives readable series names
  in tab_placebo / tab_event_tests_* and labels Data Processing & Outsourced Services by its sector in most quarters (IT).
- experiments/fixes_2026-11-24/regen_figures_2023.py patched (original kept as regen_figures_2023.orig.py here):
  Figure 4.3 profiles cut at the two largest gaps (Materials moves to the middle group); Figure 4.7 annotation
  "only the 2023 movers differ from here" and lower axis widened so the 2016-2018 gaps are not clipped.
- Profile rule decision: gap rule adopted (reversible: restore the .orig script and the old Chapter 3/4 sentences).
- Build: the device VM lacks biblatex and Portuguese babel; the PDF was built in the cloud workspace (TeX Live 2023 + biber).
