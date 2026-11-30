"""R2 rerun of worker 0 (30 Nov 2026): the original part0 lacked quarters; this reruns the same quarters, same seeds, in sub-chunks.
Usage: python r2_card_rerun.py <sub> <n_sub> main   -> out/rerun/card_main_part0_sub<sub>.csv
Original docstring follows.
R2 (supervisor point 3, reviewer: universe): the signature card under two nulls and two universes.
  null 'label'  : sector labels permuted among labelled nodes (keeps sector sizes; the null used in the thesis)
  null 'degree' : labels permuted only among nodes of similar degree in that layer (deciles of TMFG degree), so a
                  random group also keeps the sector's degree profile
  source 'main' : the locked 126-day networks; 'strict' : networks/strict (point-in-time members only, r1)
Usage: python r2_card.py <worker> <n_workers> <source>"""
from rcommon import *
sub_, nsub_, src = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; w_, nw_ = 0, 4; NPERM = 1000
R, meta = U.load(); Q = [q for h, q, p in U.units(R.index) if h == 126]; rows = []
def load(q):
    if src == "main": return load_unit(126, q)
    z = np.load(NETS / "strict" / f"{q}.npz"); return {k: z[k] for k in z.files}
for qi, q in enumerate(Q):
    if qi % nw_ != w_: continue
    if (qi // nw_) % nsub_ != sub_: continue
    import time; t0 = time.time()
    z = load(q); nodes = z["nodes"]; n = len(nodes)
    lab = pit_labels_2023(meta, q).reindex(nodes); ok = lab.notna().to_numpy(); sectors = sorted(lab[ok].unique()); K = len(sectors)
    code = np.full(n, -1); code[ok] = pd.Categorical(lab[ok], categories=sectors).codes; idx_ok = np.where(ok)[0]; nsec = np.bincount(code[ok], minlength=K)
    res = {}
    for layer in ("pearson", "resid"):
        e = z[f"{layer}_edges"]; best = z[f"{layer}_parts"][int(np.argmax(z[f"{layer}_q"]))]
        deg = np.bincount(e.ravel(), minlength=n).astype(float); nc = best.max() + 1
        obs = card_feats(e, best, deg, nc, code, K)
        bins = pd.qcut(pd.Series(deg[idx_ok]).rank(method="first"), 10, labels=False).to_numpy()
        strata = [idx_ok[bins == b] for b in range(10)]
        for nul in ("label", "degree"):
            rng = np.random.default_rng(zlib.crc32(f"r2-{src}-{nul}-{layer}-{q}".encode())); acc = [[], [], []]
            for _ in range(NPERM):
                c = code.copy()
                if nul == "label": c[idx_ok] = rng.permutation(code[idx_ok])
                else:
                    for s in strata: c[s] = rng.permutation(code[s])
                f = card_feats(e, best, deg, nc, c, K)
                for j in range(3): acc[j].append(f[j])
            res[(layer, nul)] = [np.array(a) for a in acc]
        res[(layer, "obs")] = obs; res[(layer, "deg")] = np.array([deg[code == k].mean() for k in range(K)])
    for k, s in enumerate(sectors):
        if nsec[k] < 3: continue
        r = dict(source=src, quarter=q, sector=s, n=int(nsec[k]))
        for layer in ("pearson", "resid"):
            ies, top, kc = (x[k] for x in res[(layer, "obs")]); r[f"{layer}_ies"], r[f"{layer}_top_share"], r[f"{layer}_k_comm"] = ies, top, kc
            r[f"{layer}_mean_degree"] = res[(layer, "deg")][k]
            for nul in ("label", "degree"):
                a = res[(layer, nul)]; i0 = a[0][:, k].mean()
                r[f"{layer}_ies_null_{nul}"] = i0; r[f"{layer}_ies_star_{nul}"] = (ies - i0) / (1 - i0)
                r[f"{layer}_top_null_{nul}"] = a[1][:, k].mean(); r[f"{layer}_k_null_{nul}"] = a[2][:, k].mean()
        r["market_effect"] = r["resid_ies"] - r["pearson_ies"]
        rows.append(r)
    print(q, round(time.time() - t0, 1), "s", flush=True)
(OUT / "rerun").mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(OUT / "rerun" / f"card_{src}_part0_sub{sub_}.csv", index=False); print("done", src, w_, len(rows), flush=True)
