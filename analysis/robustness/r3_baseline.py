"""R3 (reviewer: no non-network baseline): mean within-sector correlation, the measure a reader could compute without
any network. For each sector and quarter (126-day, same nodes and labels as the card): mean pairwise correlation inside
the sector, the mean over all pairs (what a random group of any size would give on average), and the excess
(within - all) / (1 - all), scaled like size-neutral cohesion. Pearson and market-residual correlation.
Usage: python r3_baseline.py <worker> <n_workers>"""
from rcommon import *
from pipeline_v2.networks import window, market_residuals
w_, nw_ = int(sys.argv[1]), int(sys.argv[2])
R, meta = U.load(); rows = []
for i, (h, q, pos) in enumerate([u for u in U.units(R.index) if u[0] == 126]):
    if i % nw_ != w_: continue
    z = load_unit(126, q); nodes = list(z["nodes"]); X = window(R, pos, h)[nodes].to_numpy(float)
    lab = pit_labels_2023(meta, q).reindex(nodes).to_numpy(object)
    for layer, Cm in (("pearson", np.corrcoef(X.T)), ("resid", np.corrcoef(market_residuals(X).T))):
        iu = np.triu_indices(len(nodes), 1); allm = Cm[iu].mean()
        for s in sorted({x for x in lab if isinstance(x, str)}):
            ix = np.where(lab == s)[0]
            if len(ix) < 3: continue
            sub = Cm[np.ix_(ix, ix)][np.triu_indices(len(ix), 1)]
            rows.append(dict(quarter=q, layer=layer, sector=s, n=len(ix), within=sub.mean(), all_pairs=allm, excess=(sub.mean() - allm) / (1 - allm)))
pd.DataFrame(rows).to_csv(OUT / f"baseline_part{w_}.csv", index=False); print("done", w_, len(rows), flush=True)
