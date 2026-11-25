# Finding 6 stress tests, 18 Nov 2026

**Locked on 19 Nov 2026 with Antonio's go-ahead:** sections 1 to 3, 5 and 6 below are in `RESULTS_LOCKED.md` sections 6c (ladder, placebos, targets), 6d (stock level) and 6e (exits), built by `experiments/stress_2026-11-18/to_tables.py`. Section 4 (matched four-cell table) is not locked. Quote the locked file, not this note.

Scripts: `f6_checks.py` (round 1, tables in `out/`), `f6_round2.py` (round 2, tables in `out2/`). 126-day windows, 81 quarter pairs,
residual-layer communities (20 Leiden runs), coefficients always taken from the previous quarter pair. Both scripts reproduce the locked
baseline exactly: sector 0.0496, sector + past correlation 0.1491, + communities 0.1533.

Target unless stated: Pearson correlation of market-residual daily returns over the next quarter. R2 is out of sample.

## 1. What communities add, as the benchmark gets harder

| Benchmark (what is already known)                                  | R2 benchmark | + communities | gain   | t (NW) | t (non-overlap, 40) | quarters > 0 |
|---|---|---|---|---|---|---|
| Same-sector yes/no                                                  | 0.0496 | 0.0749 | 0.0253 | 9.2  | 11.9 | 1.00 |
| + same sub-industry yes/no                                          | 0.0615 | 0.0827 | 0.0212 | 9.0  | 11.5 | 0.99 |
| + average past correlation of the two sectors (sector-pair average) | 0.1006 | 0.1148 | 0.0143 | 7.5  | 10.0 | 0.99 |
| Same-sector + the pair's own past correlation                       | 0.1491 | 0.1533 | 0.0041 | 11.9 | 11.9 | 0.96 |
| + sector-pair average                                               | 0.1647 | 0.1676 | 0.0028 | 12.9 | 11.4 | 0.95 |
| + past correlation allowed to be curved (cubic)                     | 0.1759 | 0.1770 | 0.0011 | 10.8 | 7.4  | 0.85 |
| + same sub-industry (everything)                                    | 0.1774 | 0.1784 | 0.0010 | 9.9  | 6.9  | 0.85 |

A direct TMFG link adds 0.0015 over sector + past correlation; communities add 0.0031 on top of that; the link adds nothing once everything else is in.

## 2. Placebos

| Fake communities                                                        | gain over same-sector | gain over sector-pair average |
|---|---|---|
| From the network of shuffled returns                                     | -0.0000 | -0.0000 |
| Real communities, membership shuffled among stocks of the same sector    | 0.0169  | -0.0001 (t -0.8) |

The second placebo keeps "which sectors are tight and which sectors sit together" and destroys which stock is where. It is worth 0.0169 against
the yes/no sector dummy and nothing against the sector-pair average. So about two thirds of the headline 0.0253 is sector-level information.

## 3. Definition of "moving together"

| Target                                           | gain over same-sector | gain over sector + past correlation (+ sector-pair average) |
|---|---|---|
| Market-residual, Pearson, next quarter (baseline) | 0.0253 (t 9.2)  | 0.0028 (t 12.9) |
| Market-residual, rank correlation                 | 0.0284 (t 9.4)  | 0.0031 (t 11.3) |
| Market-residual, next two quarters                | 0.0350 (t 10.7) | 0.0044 (t 10.4); cubic 0.0017 (t 8.1) |
| Raw returns (market left in)                      | 0.0085 (t 5.6)  | 0.0007 (t 1.5; non-overlap 0.6) and 0.0001 (t 0.5) with sector-pair average |

## 4. The four-cell table, matched

Same-sector pairs sorted into deciles of past correlation and quintiles of sector tightness. Same-community minus different-community
next-quarter correlation: 0.024 to 0.035 in deciles 1 to 9. The top decile (0.144) is too wide to count as matched.
Unmatched gap in the locked table: 0.249 - 0.060 = 0.189.

## 5. Stock level (next-quarter correlation of a stock with a leave-one-out group average, residual returns)

| Stocks                                                   | with own sector | with own community | with host sector |
|---|---|---|---|
| All (652 per quarter)                                    | 0.307 | 0.297 (difference t -1.6) | |
| Home: community led by own sector (384)                  | 0.388 | 0.410 (t 5.9, 85% of quarters) | |
| Away: community led by another sector (268)              | 0.189 | 0.136 (t -4.5) | 0.056 (t -19.6) |

## 6. Exits (home in at least 16 of 20 runs two quarters earlier, away in at least 16 of 20 now; same sector label; windows do not overlap)

5,927 exits (75 per quarter, 780 stocks) against 20,481 stocks that stayed home. Returns are summed daily returns net of the cross-section,
then net of the stock's own sector.

| Outcome (exit minus stayed home)                       | difference | t (NW) | quarters > 0 |
|---|---|---|---|
| Size of the move during the 126 days, either direction | +3.0 points | 11.1 | 0.90 |
| Signed return during the 126 days                      | +0.7 points | 1.5  | 0.57 |
| Signed return in the following quarter                 | -0.1 points | -0.4 | 0.49 |

By direction (own sector to host sector, at least 30 events and 10 quarters, t across quarters): 48 directions; following-quarter return
significant at 5% in 5 (2.4 expected by chance); none survives Benjamini-Hochberg. Same for the return during the move (3 of 48, none survives).

**20 Nov 2026:** the exits check (section 6e) and the rank-correlation and two-quarter target rows of 6c were dropped from RESULTS_LOCKED.md with Antonio's go-ahead. The dropped tables are in `dropped_2026-11-20/`.
