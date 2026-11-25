# Analysis fixes, 24 Nov 2026 (not in RESULTS_LOCKED.md)

**Approved by Antonio on 25 Nov 2026 for use in the thesis text.** The 2023-aware labels, the corrected sub-industries and the s9 networks are the main specification from here on. RESULTS_LOCKED.md has not been merged yet.

Run on the device VM (numpy/pandas only) against the stored v2 networks; no pipeline file, config or locked table was changed. Every script reproduces the locked number first under the old labels (scheme `pit`), then reruns with the 2023 revision added (`pit2023`). Scripts `s1`–`s9` in this folder; outputs in `out/`.

## 1. 2023 GICS revision added to the point-in-time labels

Effective after the close on 17 March 2023, so the 2023Q1 quarter-end carries the new labels. Movers (18 nodes): the 14 S&P 500 constituents listed by S&P DJI and SSGA (Visa, Mastercard, PayPal, FIS, Fiserv, Global Payments, Jack Henry, Fleetcor: IT to Financials; ADP, Paychex, Broadridge: IT to Industrials; Target, Dollar General (2 segments), Dollar Tree: Consumer Discretionary to Staples) plus Paycom (IT Application Software at index entry in Jan 2020, Industrials now; switch date assumed 2023Q1), Western Union (DP&OS discontinued; not an index member in 2023) and Alliance Data / Bread Financial (IT DP&OS in June 2020; switch date uncertain, assumed 2023Q1).

Alignment (mean over quarters):

| horizon | layer | AMI locked | AMI 2023 | same-sector edges locked | same-sector edges 2023 |
|---|---|---|---|---|---|
| 63 | partial | 0.047 | 0.047 | 0.242 | 0.245 |
| 63 | pearson | 0.298 | 0.302 | 0.53 | 0.536 |
| 63 | resid | 0.294 | 0.298 | 0.54 | 0.547 |
| 126 | partial | 0.054 | 0.054 | 0.265 | 0.268 |
| 126 | pearson | 0.367 | 0.372 | 0.597 | 0.604 |
| 126 | resid | 0.378 | 0.384 | 0.629 | 0.638 |
| 252 | partial | 0.056 | 0.057 | 0.277 | 0.28 |
| 252 | pearson | 0.424 | 0.43 | 0.647 | 0.655 |
| 252 | resid | 0.47 | 0.476 | 0.708 | 0.718 |

## 2. Signature card with 2023 labels (Pearson, 126-day, 1,000 label permutations)

| sector | size_neutral pit | size_neutral pit2023 | top_share pit | top_share pit2023 | k_ratio pit | k_ratio pit2023 | market_effect pit | market_effect pit2023 | t_nw4 pit | t_nw4 pit2023 |
|---|---|---|---|---|---|---|---|---|---|---|
| Energy | 0.844 | 0.844 | 0.872 | 0.872 | 0.233 | 0.233 | -0.038 | -0.038 | -3.975 | -3.975 |
| Utilities | 0.819 | 0.819 | 0.911 | 0.911 | 0.226 | 0.226 | -0.073 | -0.073 | -6.676 | -6.676 |
| Real Estate | 0.756 | 0.756 | 0.772 | 0.772 | 0.379 | 0.379 | 0.023 | 0.023 | 1.066 | 1.066 |
| Financials | 0.604 | 0.623 | 0.327 | 0.344 | 0.661 | 0.627 | 0.069 | 0.08 | 9.97 | 10.404 |
| Health Care | 0.507 | 0.507 | 0.348 | 0.348 | 0.725 | 0.725 | 0.063 | 0.063 | 4.749 | 4.749 |
| Information Technology | 0.504 | 0.507 | 0.397 | 0.375 | 0.707 | 0.725 | 0.038 | 0.037 | 5.405 | 5.227 |
| Consumer Staples | 0.469 | 0.482 | 0.462 | 0.486 | 0.737 | 0.726 | 0.015 | 0.016 | 0.808 | 0.82 |
| Industrials | 0.432 | 0.439 | 0.359 | 0.368 | 0.756 | 0.749 | 0.022 | 0.025 | 3.66 | 3.914 |
| Consumer Discretionary | 0.416 | 0.438 | 0.278 | 0.283 | 0.8 | 0.805 | 0.057 | 0.06 | 8.735 | 8.514 |
| Materials | 0.379 | 0.379 | 0.426 | 0.426 | 0.586 | 0.586 | 0.027 | 0.027 | 3.367 | 3.367 |
| Telecommunication Services | 0.243 | 0.243 | 0.454 | 0.454 | 0.693 | 0.693 | 0.031 | 0.031 | 1.804 | 1.804 |
| Communication Services | 0.224 | 0.224 | 0.299 | 0.299 | 0.719 | 0.719 | 0.06 | 0.06 | 6.405 | 6.405 |

Profile rule (proposed): block = size-neutral cohesion >= 0.70 and largest-community share >= 0.70 (Energy, Utilities, Real Estate); cohesive but split = 0.40 <= size-neutral < 0.70 (Financials, Health Care, IT, Staples, Industrials, Cons. Discretionary); loose = size-neutral < 0.40 (Materials, Telecom, Comm. Services).

## 3. Recession block placebo with Benjamini-Hochberg (2023 labels)

| series | a | recession_quarters | calm | recession | diff | placements | p_block | p_bh_within_series | p_bh_all_sector_tests |
|---|---|---|---|---|---|---|---|---|---|
| pearson_ies | Telecommunication Services | 6 | 0.222 | 0.487 | 0.264 | 52 | 0.019 | 0.182 | 0.132 |
| pearson_ies | Real Estate | 2 | 0.783 | 0.549 | -0.234 | 33 | 0.03 | 0.182 | 0.162 |
| pearson_ies | Utilities | 8 | 0.836 | 0.754 | -0.081 | 5700 | 0.11 | 0.44 | 0.352 |
| pearson_ies | Materials | 8 | 0.417 | 0.355 | -0.063 | 5700 | 0.246 | 0.737 | 0.667 |
| pearson_ies | Communication Services | 2 | 0.26 | 0.191 | -0.07 | 24 | 0.417 | 0.772 | 0.8 |
| pearson_ies | Health Care | 8 | 0.572 | 0.468 | -0.105 | 5700 | 0.458 | 0.772 | 0.845 |
| pearson_ies | Industrials | 8 | 0.514 | 0.479 | -0.036 | 5700 | 0.571 | 0.772 | 0.857 |
| pearson_ies | Consumer Staples | 8 | 0.523 | 0.421 | -0.102 | 5700 | 0.576 | 0.772 | 0.857 |
| pearson_ies | Energy | 8 | 0.858 | 0.817 | -0.04 | 5700 | 0.589 | 0.772 | 0.857 |
| pearson_ies | Information Technology | 8 | 0.583 | 0.552 | -0.031 | 5700 | 0.716 | 0.772 | 0.94 |
| pearson_ies | Financials | 8 | 0.686 | 0.672 | -0.014 | 5700 | 0.766 | 0.772 | 0.94 |
| pearson_ies | Consumer Discretionary | 8 | 0.525 | 0.543 | 0.018 | 5700 | 0.772 | 0.772 | 0.94 |
| pearson_top_share | Utilities | 8 | 0.92 | 0.829 | -0.091 | 5700 | 0.007 | 0.052 | 0.132 |
| pearson_top_share | Consumer Discretionary | 8 | 0.27 | 0.405 | 0.136 | 5700 | 0.009 | 0.052 | 0.132 |
| pearson_top_share | Telecommunication Services | 6 | 0.429 | 0.667 | 0.238 | 52 | 0.019 | 0.077 | 0.132 |
| pearson_top_share | Real Estate | 2 | 0.788 | 0.514 | -0.275 | 33 | 0.061 | 0.182 | 0.291 |
| pearson_top_share | Communication Services | 2 | 0.304 | 0.232 | -0.073 | 24 | 0.25 | 0.596 | 0.667 |
| pearson_top_share | Information Technology | 8 | 0.379 | 0.333 | -0.046 | 5700 | 0.363 | 0.596 | 0.8 |
| pearson_top_share | Consumer Staples | 8 | 0.499 | 0.368 | -0.131 | 5700 | 0.374 | 0.596 | 0.8 |
| pearson_top_share | Financials | 8 | 0.349 | 0.3 | -0.049 | 5700 | 0.397 | 0.596 | 0.8 |
| pearson_top_share | Health Care | 8 | 0.352 | 0.304 | -0.048 | 5700 | 0.586 | 0.781 | 0.857 |
| pearson_top_share | Energy | 8 | 0.87 | 0.889 | 0.019 | 5700 | 0.862 | 0.901 | 0.94 |
| pearson_top_share | Industrials | 8 | 0.369 | 0.363 | -0.006 | 5700 | 0.889 | 0.901 | 0.94 |
| pearson_top_share | Materials | 8 | 0.426 | 0.433 | 0.008 | 5700 | 0.901 | 0.901 | 0.94 |

Within and between-sector mixing lift:

| kind | series | calm | recession | p_block |
|---|---|---|---|---|
| mix_summary_pearson | within | 9.212 | 9.204 | 0.996 |
| mix_summary_pearson | between | 0.476 | 0.502 | 0.862 |
| mix_summary_resid | within | 8.818 | 8.62 | 0.859 |
| mix_summary_resid | between | 0.474 | 0.511 | 0.668 |

Sector pairs (Pearson): 77 pairs, 2 with block p < 0.05, smallest BH-adjusted p = 0.905.

## 4. Cross-sector stocks with dated labels (126-day, 40+ quarters, host share >= 0.40)

### pearson: 18 stocks (locked: 22); 6 at host share >= 0.50 (locked: 10)

| company | sector_now | quarters | misfit_share | host_sector | host_share |
|---|---|---|---|---|---|
| TESLA INC | Consumer Discretionary | 57 | 0.88 | Information Technology | 0.63 |
| AMAZON COM INC | Consumer Discretionary | 82 | 0.89 | Information Technology | 0.61 |
| FORTUNE BRANDS INNOVATIONS INC | Industrials | 51 | 0.76 | Consumer Discretionary | 0.57 |
| MASCO CORP | Industrials | 82 | 0.77 | Consumer Discretionary | 0.55 |
| ROPER TECHNOLOGIES INC | Information Technology | 82 | 0.84 | Industrials | 0.54 |
| NETFLIX INC | Communication Services | 82 | 0.85 | Information Technology | 0.52 |
| TELEDYNE TECHNOLOGIES | Information Technology | 82 | 0.85 | Industrials | 0.49 |
| BUILDERS FIRSTSOURCE INC | Industrials | 77 | 0.85 | Consumer Discretionary | 0.47 |
| AVERY DENNISON CORP | Materials | 82 | 0.86 | Industrials | 0.46 |
| Questar (STR); S&P 500 until Jun 2010 then MidCap 400; acquired by Dominion Sep 2016 | Utilities | 48 | 0.52 | Energy | 0.46 |
| TEGNA INC | Communication Services | 82 | 0.82 | Financials | 0.45 |
| Meta Platforms Inc | Communication Services | 49 | 0.72 | Information Technology | 0.45 |
| NEWMONT CORP | Materials | 82 | 0.9 | Energy | 0.41 |
| P P G INDUSTRIES INC | Materials | 82 | 0.8 | Industrials | 0.41 |
| VULCAN MATERIALS CO | Materials | 82 | 0.91 | Industrials | 0.41 |
| MARTIN MARIETTA MATERIALS INC | Materials | 82 | 0.92 | Industrials | 0.4 |
| COSTAR GROUP INC | Real Estate | 82 | 0.84 | Information Technology | 0.4 |
| Viacom / CBS Corp to 2014-07; later dates masked in v2_splice_drops.csv | Communication Services | 40 | 0.59 | Financials | 0.4 |

### resid: 22 stocks (locked: 26); 7 at host share >= 0.50 (locked: 11)

| company | sector_now | quarters | misfit_share | host_sector | host_share |
|---|---|---|---|---|---|
| TESLA INC | Consumer Discretionary | 57 | 0.91 | Information Technology | 0.65 |
| FORTUNE BRANDS INNOVATIONS INC | Industrials | 51 | 0.79 | Consumer Discretionary | 0.61 |
| MASCO CORP | Industrials | 82 | 0.79 | Consumer Discretionary | 0.6 |
| AMAZON COM INC | Consumer Discretionary | 82 | 0.87 | Information Technology | 0.56 |
| Questar (STR); S&P 500 until Jun 2010 then MidCap 400; acquired by Dominion Sep 2016 | Utilities | 48 | 0.56 | Energy | 0.52 |
| AMERICAN AIRLINES GROUP INC | Industrials | 43 | 0.82 | Consumer Discretionary | 0.51 |
| COTY INC | Consumer Staples | 45 | 0.83 | Consumer Discretionary | 0.51 |
| BUILDERS FIRSTSOURCE INC | Industrials | 77 | 0.83 | Consumer Discretionary | 0.48 |
| TELEDYNE TECHNOLOGIES | Information Technology | 82 | 0.87 | Industrials | 0.48 |
| COSTCO WHOLESALE CORP | Consumer Staples | 82 | 0.76 | Consumer Discretionary | 0.48 |
| Meta Platforms Inc | Communication Services | 49 | 0.79 | Information Technology | 0.47 |
| NETFLIX INC | Communication Services | 82 | 0.82 | Information Technology | 0.45 |
| LOUISIANA PACIFIC CORP | Materials | 82 | 0.9 | Consumer Discretionary | 0.45 |
| COSTAR GROUP INC | Real Estate | 82 | 0.9 | Information Technology | 0.44 |
| ALASKA AIRGROUP INC | Industrials | 82 | 0.83 | Consumer Discretionary | 0.44 |
| ROPER TECHNOLOGIES INC | Information Technology | 82 | 0.85 | Industrials | 0.44 |
| SHERWIN WILLIAMS CO | Materials | 82 | 0.93 | Consumer Discretionary | 0.43 |
| C F INDUSTRIES HOLDINGS INC | Materials | 76 | 0.8 | Energy | 0.42 |
| DELTA AIR LINES INC | Industrials | 69 | 0.83 | Consumer Discretionary | 0.42 |
| U A L CORP | Industrials | 74 | 0.83 | Consumer Discretionary | 0.42 |
| MOSAIC CO | Materials | 79 | 0.76 | Energy | 0.41 |
| DANAHER CORP | Health Care | 82 | 0.66 | Industrials | 0.4 |

Dropped out under dated labels (Pearson): Target, Dollar General, Dollar Tree, Paycom (2023 movers), Walmart and New York Times. Teledyne joined the S&P 500 in June 2020 classified Industrials (Aerospace & Defense) and is IT today, so its Industrials host is mostly a label artefact; Roper (Industrials host) has an unverified sector history. Neither is fixed here because the switch dates are unknown.

Stock level, next-quarter market-residual correlation (resid communities): away stocks with own sector 0.191, with host sector 0.053; home stocks with own sector 0.389 (locked: 0.189, 0.056, 0.388).

## 5. Industry tree: 2023 labels and a pair-order bug

pipeline_v2/industries.py stores a sub-industry pair as (a,b) or (b,a) depending on the quarter, and tree.py keeps only one of the two partial averages. Merging them (quarter-weighted): locked labels 64 of 78 nearest neighbours in own sector (locked figure says 62; resid 63, locked 59); with 2023 labels 65 of 78 (resid 62); random expectation 0.101. Exceptions with 2023 labels and merged pairs (Pearson): building products-homebuilding 0.385 (locked 0.428), systems software-interactive media 0.364, airlines-hotels 0.281, environmental services-insurance brokers 0.223, research & consulting-systems software 0.223, electronic equipment-industrial machinery 0.216, data processing-research & consulting 0.214, publishing-asset managers 0.188, autos-construction machinery 0.166, food retail-apparel retail 0.159, restaurants-interactive media 0.152. Food retail-video games and staples merchandise retail-apparel retail disappear. Tightest pairs: drilling-oilfield services 0.951, electric-multi utilities 0.936, apartment-retail REITs 0.910.

Data note: sub-industries come from GICS_Master_list.csv joined on ticker, and some rows look wrong (Family Dollar: Computer & Electronics Retail; Total System Services: Systems Software; Paycom: Research & Consulting Services; Leidos, Pitney Bowes, Nielsen: HR & Employment Services). Worth a manual check of the master list before quoting sub-industry results.

## 6. Forecast with 2023 labels (126-day, 80 targets)

| scheme | test | r2_bench | r2_with | gain | t_nw4 | t_nonoverlap | share_pos |
|---|---|---|---|---|---|---|---|
| pit | G | 0.0496 | 0.0749 | 0.0253 | 9.1536 | 11.9109 | 1.0 |
| pit | GS | 0.0615 | 0.0827 | 0.0212 | 8.9676 | 11.5212 | 1.0 |
| pit | GB | 0.1006 | 0.1148 | 0.0143 | 7.4576 | 10.0133 | 1.0 |
| pit | GL | 0.1491 | 0.1533 | 0.0041 | 11.9151 | 11.928 | 0.95 |
| pit | GBL | 0.1647 | 0.1676 | 0.0028 | 12.8663 | 11.385 | 0.975 |
| pit | GBL3 | 0.1759 | 0.177 | 0.0011 | 10.8384 | 7.3978 | 0.875 |
| pit | GSBL3 | 0.1774 | 0.1784 | 0.001 | 9.9328 | 6.867 | 0.875 |
| pit | placebo: within-sector shuffle over G | 0.0496 | 0.0663 | 0.0168 | 8.8227 | 10.3188 | 1.0 |
| pit | placebo: within-sector shuffle over GB | 0.1006 | 0.1005 | -0.0001 | -0.7586 | -1.5609 | 0.45 |
| pit | placebo: shuffled-return communities over G | 0.0496 | 0.0496 | -0.0 | -3.4667 | -1.7894 | 0.35 |
| pit | raw target over G | 0.0264 | 0.0348 | 0.0085 | 5.6399 | 6.8097 | 0.925 |
| pit | raw target over G+lag | 0.0757 | 0.0764 | 0.0007 | 1.5087 | 0.5675 | 0.55 |
| pit | raw target over G+bm+lag | 0.0797 | 0.0799 | 0.0001 | 0.4746 | -0.4331 | 0.575 |
| pit2023 | G | 0.0514 | 0.0759 | 0.0246 | 9.0528 | 11.8332 | 1.0 |
| pit2023 | GS | 0.0629 | 0.0836 | 0.0206 | 8.8703 | 11.4601 | 1.0 |
| pit2023 | GB | 0.1033 | 0.1169 | 0.0136 | 7.1952 | 9.6866 | 1.0 |
| pit2023 | GL | 0.1498 | 0.1538 | 0.004 | 12.2068 | 11.6739 | 0.95 |
| pit2023 | GBL | 0.1658 | 0.1685 | 0.0027 | 13.9046 | 11.2836 | 0.975 |
| pit2023 | GBL3 | 0.1768 | 0.1778 | 0.001 | 11.7005 | 7.2067 | 0.85 |
| pit2023 | GSBL3 | 0.1782 | 0.1791 | 0.0009 | 10.7233 | 6.6943 | 0.85 |
| pit2023 | placebo: within-sector shuffle over G | 0.0514 | 0.0686 | 0.0172 | 8.8314 | 10.1446 | 0.975 |
| pit2023 | placebo: within-sector shuffle over GB | 0.1033 | 0.1033 | -0.0001 | -0.7375 | -1.2805 | 0.4 |
| pit2023 | placebo: shuffled-return communities over G | 0.0514 | 0.0514 | -0.0 | -3.4438 | -1.7209 | 0.375 |
| pit2023 | raw target over G | 0.026 | 0.0344 | 0.0083 | 5.6453 | 6.8784 | 0.925 |
| pit2023 | raw target over G+lag | 0.0755 | 0.0761 | 0.0006 | 1.5486 | 0.595 | 0.55 |
| pit2023 | raw target over G+bm+lag | 0.0795 | 0.0796 | 0.0001 | 0.4467 | -0.485 | 0.525 |

Buckets and pair cells (resid communities):

| scheme | horizon | same_comm | same_sector | bucket_t | y_g1c1 | y_g1c0 | y_g0c1 | y_g0c0 |
|---|---|---|---|---|---|---|---|---|
| pit | 126 | 0.128 | 0.108 | 4.846 | 0.249 | 0.06 | 0.042 | -0.014 |
| pit2023 | 126 | 0.128 | 0.109 | 4.31 | 0.248 | 0.062 | 0.041 | -0.014 |
| pit2023 | 63 | 0.111 | 0.109 | 0.408 | 0.262 | 0.069 | 0.031 | -0.013 |
| pit2023 | 252 | 0.143 | 0.11 | 7.875 | 0.233 | 0.057 | 0.05 | -0.014 |

## 7. Missing constituents, 2008-09

About 42-52 of ~497 constituents are absent from each 126-day network between 2007Q4 and 2009Q4. Some are ticker mismatches only (GOOGL vs GOOG, ANTM vs ELV), so true coverage is slightly higher than 93.3%. Truly absent from the vendor file for the whole sample: Bank of America, Omnicom, Marathon Oil, Time Warner, Goodyear, Viacom, IAC, Terex, Unisys and others; Washington Mutual, Wachovia, XL Capital and Commerce Bancorp among the financials. Financials index members present in the networks: 89 (2007Q4) to 81 (2009Q2). The thesis statement that missing firms are mostly delisted ones should be corrected: some large, long-lived constituents (notably Bank of America) are missing throughout. Full list: out/missing_constituents_2008.csv.

## 8. Communication Services power bound (from the locked event_placebo table)

Across other dates, the 5th and 95th percentiles of the 2018 Communication Services cohesion change are -0.102 and +0.114 (Pearson) and -0.076 and +0.102 (market-residual).

## 7b. Missing-constituent audit, full sample (s8_missing_audit.py)

Index membership file vs. the vendor price file, every quarter 2004Q3-2024Q4. 86 index tickers never match a kept node: 4 are aliases of a node that is present (GOOGL, UAA and two others) and 82 are real absences (some are one firm under two tickers, e.g. Anthem/Elevance, Viacom/ViacomCBS/Paramount). Largest by days in the index: Bank of America (whole sample), Omnicom, Marathon Oil, Anthem/Elevance, Goodyear, CA, Praxair, XL, L3, Time Warner, Monsanto, Viacom, EMC, Altera, Gartner, Truist, Steris, West Pharmaceutical. Several have the ticker reused in the vendor file by a later, non-member firm (P10 for PX, Spruce Power for XL), which the membership filter correctly drops. Truist: the BB&T node ends in 2019 and the later stretch is masked in v2_splice_drops.csv.

Company-level coverage (constituents present in the quarter's 126-day network / index constituents): mean 0.957, min 0.886 (2004Q3), max 0.986. By sector, mean over quarters: Communication Services 0.915, Consumer Discretionary 0.930, IT 0.934, Materials 0.946, Health Care 0.947, Energy 0.962, Financials 0.967, Staples 0.979, Industrials 0.981, Utilities 0.983, Real Estate 1.000. Financials miss 2-5 members per 2008-09 window, including Bank of America, Washington Mutual, Wachovia, Commerce Bancorp and XL. Not fixable without a new price source; universe stays all-time members (decision 24 Nov).

Outputs: out/unmatched_constituents_classified.csv, out/coverage_by_sector.csv.

## 7c. Sub-industry corrections (subindustry_corrections.csv, company_name_fixes.csv)

Sub-industries come from GICS_Master_list.csv joined on the first matching ticker. 336 rows of that file (upper-case names) carry unreliable sub-industries, and 151 kept nodes had none. subindustry_corrections.csv sets 207 nodes: 56 relabels of clearly wrong rows (Foot Locker, Gap, Abercrombie and Urban Outfitters were Home Improvement Retail; Pool and LKQ were Department Stores; Family Dollar was Computer & Electronics Retail; Citrix and ANSYS were Technology Hardware; Total System Services and First Data were Systems Software; Pitney Bowes and Nielsen were HR & Employment Services; R R Donnelley was Asset Management; Discovery was Integrated Telecom; and others) and 151 fills for nodes with no sub-industry (Bank of New York Mellon, Berkshire, Marsh & McLennan, Macy's, Kohl's, Nordstrom, Bear Stearns, Merrill Lynch, Fannie Mae, Freddie Mac, Yahoo and others). Every kept node now has a sub-industry. Labels use 2023 GICS names; firms delisted before the 2016 and 2018 sector changes keep their last sector, so Broadcasting, Cable & Satellite, Publishing, Office REITs and Timber REITs span two sectors in the static table. The 2023 movers still use their pre-2023 sub-industry before 2023Q1. company_name_fixes.csv lists 7 nodes whose vendor name belongs to a later holder of the ticker (El Paso shown as Empire Petroleum, Schering-Plough as Spyglass Pharma, BB&T as Beacon Financial, Mellon as Mountain National Bancshares, and others); display only, no effect on numbers. Neither file is read by pipeline_v2; common.py applies the sub-industry file (set SUB_FIX=0 to switch it off). Earlier outputs kept in out/presubfix/.

Effect (126-day, 2023 sector labels):
- Sub-industries with 4+ stocks in 40+ quarters: 67 (before: 57); mean top share 0.696 (0.705); mean IES 0.274 (0.271); 13 with top share >= 0.90 (13). New groups: Apparel Retail, Automotive Parts, Automotive Retail, Broadcasting, Broadline Retail, EMS, Environmental Services, IT Consulting, IPPs, Office REITs, Personal Care, Soft Drinks. Home Improvement and Homefurnishing Retail drop below 4 stocks once the wrong members leave. Regional Banks grows from 10 to 16 stocks on average, IES 0.34 to 0.50, top share 0.92 to 0.88.
- Tightest groups: Homebuilding, Multi-Family REITs, Refining (0.99), Airlines, Oilfield Services (0.98), Office REITs, Multi-Utilities, Steel, Rail (0.97). Loosest: Restaurants 0.41, Technology Hardware 0.42, Personal Care 0.43, Electronic Equipment 0.45, Pharmaceuticals 0.46, Data Processing 0.46.
- Industry tree (pairs merged): 72 of 86 nearest neighbours in own sector, Pearson (before: 65 of 78), 73 of 86 resid (62 of 78); random 0.104. Exceptions (Pearson): building products-homebuilding 0.385, video games-systems software 0.321, interactive media-systems software 0.307, airlines-hotels 0.281, electronic equipment-electrical components 0.226, research & consulting-exchanges & data 0.217, data processing-research & consulting 0.209, movies & entertainment-systems software 0.204, distributors-trucking 0.201, environmental services-insurance brokers 0.186, diversified support-data processing 0.172, education-broadcasting 0.157, food retail-general merchandise 0.156. Tightest pairs: drilling-oilfield services 0.943, electric-multi utilities 0.933, retail-office REITs 0.929.
- Forecast ladder (pit2023): GS benchmark R2 0.0657 (before 0.0629); community gain over GS 0.0198 (0.0206), t 8.5; over GSBL3 0.0009 (0.0009), t 10.4, share positive 0.85. Other rows unchanged (they do not use sub-industry).
- Cross-sector stock table and stock-level test do not use sub-industries; unchanged.

## 9. New networks (s9_networks.py, s9_summary.py; igraph 1.0.0, leidenalg 0.12.0 now installed on the VM)

Same TMFG builder and 20-seed Leiden as pipeline_v2.networks, same complete-case windows. Stored in experiments/fixes_2026-11-24/networks/. AMI against 2023-aware labels.

**Leave-one-out market factor.** Each stock is residualised on the equal-weight mean of the other N-1 stocks. AMI is the same as the locked resid layer to three decimals at every horizon (126-day: 0.3844 vs 0.3844, largest quarterly difference 0.0015; 63-day 0.2978 vs 0.2978; 252-day 0.4763 vs 0.4764, largest difference 0.0078). Market effect (IES resid - IES Pearson, 126-day): Utilities -0.0730 both ways, Energy -0.0376 both ways, no sector differs by more than 0.0001 on average; largest sector-quarter IES difference 0.0061. The self-inclusion of the stock in the factor (weight about 1/655) does not drive the negative Utilities and Energy effects.

**20 shuffled-null draws per window (126-day).** Mean AMI -0.0001; average within-quarter 95% band [-0.0084, 0.0087]; average sd 0.0052; highest single draw over all 82 x 20 = 0.0212. The locked single draw sits inside the 20-draw band in 82% of quarters. Pearson AMI exceeds the highest null draw by at least 0.18 in every quarter. Modularity of the null TMFG: 0.864 [0.857, 0.871], above Pearson 0.824 and close to resid 0.868: TMFG modularity says nothing about structure by itself and should not be reported as evidence of it.

**Modes (126-day).** Modes 2-10 only: AMI 0.373, same-sector edges 0.579 (Pearson 0.372 / 0.604; mode 1 removed, pca1: 0.382 / 0.636). Modes 11+ only (networks_ext/pca10): AMI 0.118, same-sector edges 0.370. Modes 2-10 minus modes 11+: -0.256 on average, t -24; modes 11+ beat modes 2-10 in one quarter only (+0.055). Modes 2-10 vs Pearson: +0.002 on average, range -0.067 to +0.099. So almost all of the sector signal sits in modes 2-10, as claimed, but modes 11+ are not empty: they keep about a third of the AMI and three times the random same-sector edge share (null 0.12).

Outputs: out/s9_variants.csv, out/s9_null_draws.csv, out/s9_loo_sectors.csv.
