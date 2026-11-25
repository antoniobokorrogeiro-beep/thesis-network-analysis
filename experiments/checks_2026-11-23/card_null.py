"""Check A (23 Nov): label-shuffle null for every card feature.
For each 126-day quarter and layer (Pearson, market-residual), point-in-time sector labels are permuted across the
labelled nodes (sector sizes kept, network and best partition fixed). Gives, per sector and quarter, the null mean and
spread of internal edge share (cohesion), share in the largest community and number of communities (granularity).
Market effect (resid minus Pearson cohesion) gets the same treatment, using one permutation for both layers."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from pipeline_v2 import config as C, universe as U
R, meta = U.load(); NPERM = 1000; rng = np.random.default_rng(20261123); rows = []
quarters = [q for h, q, p in U.units(R.index) if h == 126]
for q in quarters:
    z = np.load(C.NET / "126" / f"{q}.npz"); nodes = z["nodes"]; n = len(nodes)
    lab = U.pit_labels(meta, q).reindex(nodes); ok = lab.notna().to_numpy()
    sectors = sorted(lab[ok].unique()); code = np.full(n, -1); code[ok] = pd.Categorical(lab[ok], categories=sectors).codes
    K = len(sectors); idx_ok = np.where(ok)[0]
    L = {}
    for layer in ("pearson", "resid"):
        e = z[f"{layer}_edges"]; best = z[f"{layer}_parts"][int(np.argmax(z[f"{layer}_q"]))]
        deg = np.bincount(e.ravel(), minlength=n).astype(float); L[layer] = (e, best, deg, best.max() + 1)
    def feats(c):
        out = {}
        for layer, (e, best, deg, nc) in L.items():
            a, b = c[e[:, 0]], c[e[:, 1]]; same = (a == b) & (a >= 0)
            ein = np.bincount(a[same], minlength=K); vol = np.bincount(c[c >= 0], weights=deg[c >= 0], minlength=K)
            ies = 2 * ein / vol
            ct = np.bincount(c[c >= 0] * nc + best[c >= 0], minlength=K * nc).reshape(K, nc)
            ns = ct.sum(1); out[layer] = (ies, ct.max(1) / ns, (ct > 0).sum(1))
        return out
    obs = feats(code); null = {l: [[], [], []] for l in L}
    for _ in range(NPERM):
        c = code.copy(); c[idx_ok] = rng.permutation(code[idx_ok]); f = feats(c)
        for l in L:
            for j in range(3): null[l][j].append(f[l][j])
    for l in L:
        for j in range(3): null[l][j] = np.array(null[l][j])
    me_null = null["resid"][0] - null["pearson"][0]; me_obs = obs["resid"][0] - obs["pearson"][0]
    nsec = np.bincount(code[ok], minlength=K)
    for k, s in enumerate(sectors):
        if nsec[k] < 3: continue
        r = dict(quarter=q, sector=s, n=int(nsec[k]))
        for l in L:
            for j, name in enumerate(("ies", "top_share", "k_comm")):
                x = null[l][j][:, k]; o = obs[l][j][k]
                r[f"{l}_{name}"] = o; r[f"{l}_{name}_null"] = x.mean(); r[f"{l}_{name}_null_sd"] = x.std()
                r[f"{l}_{name}_pct"] = (x < o).mean() + 0.5 * (x == o).mean()
        r["market_effect"] = me_obs[k]; r["market_effect_null"] = me_null[:, k].mean(); r["market_effect_null_sd"] = me_null[:, k].std()
        rows.append(r)
    print(q, flush=True)
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
