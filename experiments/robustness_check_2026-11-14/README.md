# Robustness check, 2026-11-14 (126-day window, 82 quarters)

Question: does the industry signal survive (a) market-mode removal, (b) a survivorship-correct universe, (c) other filters?

Run order: `prepare_matrices.py <repo>` then `run_robustness.py <repo> pipe|ent 126 out.csv K0 K1` (K0..K1 = quarter index range), then `plot.py <this dir>`.

- `results_pipe_126.csv`: thesis node set (ticker pivot, global 20% missingness filter, ffill+median) -> replicates thesis numbers (Pearson TMFG 0.386, MST 0.362, LW partial 0.063).
- `results_ent_126.csv`: entity_id pivot, no global filter, per-window >=95% coverage (about 690 nodes per quarter).

Variants: pearson_tmfg, pearson_mst, pearson_threshold_3n6 (top 3N-6 correlations), pearson_hclust11 (average linkage cut at 11),
mktresid_tmfg / mktresid_hclust11 (residuals of a one-factor regression on the equal-weight market return),
lwpartial_abs_tmfg (thesis partial layer), shuffled_null_tmfg (each series permuted in time).

Caveats: single Leiden seed (42), equal-weight market proxy, static GICS labels, 126-day window only. Scratch code, not pipeline-grade.
