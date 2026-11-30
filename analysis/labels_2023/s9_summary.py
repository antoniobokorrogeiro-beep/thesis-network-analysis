"""Summaries for s9 networks: AMI / same-sector edges / modularity per variant, 2023-aware labels; LOO market effect by sector;
spread of 20 shuffled-null draws; modes-only networks."""
from common import *
from s9_networks import path as npath
EXT = C.V2 / "networks_ext"
R, meta = U.load(); rows, sec_rows = [], []
def stats(lab, e, parts, qual):
    ok = np.array([isinstance(v, str) for v in lab]); a = [ami(lab[ok], p[ok]) for p in parts]
    return dict(ami=float(np.mean(a)), same_edge=float((lab[e[:, 0]] == lab[e[:, 1]]).mean()), modularity=float(np.mean(qual)), n_comm=float(np.mean([len(np.unique(p)) for p in parts])))
def ies(lab, e, n):
    deg = np.bincount(e.ravel(), minlength=n).astype(float); out = {}
    for s in pd.unique(lab[[isinstance(v, str) for v in lab]]):
        m = lab == s
        if m.sum() < 3: continue
        out[s] = 2 * ((lab[e[:, 0]] == s) & (lab[e[:, 1]] == s)).sum() / deg[m].sum()
    return out
for h in (63, 126, 252):
    for _, q, pos in [u for u in U.units(R.index) if u[0] == h]:
        z = load_unit(h, q); nodes = list(z["nodes"]); n = len(nodes); lab = pit_labels_2023(meta, q).reindex(nodes).to_numpy(object)
        V = {"pearson": (z["pearson_edges"], z["pearson_parts"], z["pearson_q"]), "resid": (z["resid_edges"], z["resid_parts"], z["resid_q"]), "null_locked": (z["null_edges"], z["null_parts"], z["null_q"])}
        extra = ["loo"] + (["m2to10"] + [f"null{k:02d}" for k in range(1, 21)] if h == 126 else [])
        for v in extra:
            p = npath(v, h, q)
            if p.exists(): y = np.load(p); assert list(y["nodes"]) == nodes; V[v] = (y["edges"], y["parts"], y["q"])
        if h == 126:
            for v in ("pca1", "pca10"):
                y = np.load(EXT / v / f"{q}.npz"); assert list(y["nodes"]) == nodes; V[v] = (y["edges"], y["parts"], y["q"])
        for v, (e, parts, qual) in V.items(): rows.append(dict(h=h, quarter=q, variant=v, n=n, **stats(lab, e, parts, qual)))
        I = {v: ies(lab, V[v][0], n) for v in ("pearson", "resid", "loo") if v in V}
        for s in I["pearson"]: sec_rows.append(dict(h=h, quarter=q, sector=s, ies_pearson=I["pearson"][s], ies_resid=I["resid"][s], ies_loo=I["loo"].get(s, np.nan)))
df = pd.DataFrame(rows); df.to_csv(OUT / "s9_variants.csv", index=False); sd = pd.DataFrame(sec_rows); sd["me_resid"] = sd.ies_resid - sd.ies_pearson; sd["me_loo"] = sd.ies_loo - sd.ies_pearson; sd.to_csv(OUT / "s9_loo_sectors.csv", index=False)
pd.set_option("display.width", 220)
print("== variant means (2023-aware labels)"); print(df[~df.variant.str.match(r"null\d")].groupby(["h", "variant"])[["ami", "same_edge", "modularity", "n_comm"]].mean().round(4).to_string())
d = df[(df.h == 126)]; piv = d.pivot(index="quarter", columns="variant", values="ami")
for a, b in [("loo", "resid"), ("m2to10", "pearson"), ("m2to10", "resid"), ("pca10", "m2to10")]:
    x = (piv[a] - piv[b]).dropna(); print(f"{a} - {b}: mean {x.mean():.4f}  min {x.min():.4f}  max {x.max():.4f}  t_nw4 {nw_t(x.values):.1f}")
for h in (63, 252):
    p2 = df[df.h == h].pivot(index="quarter", columns="variant", values="ami"); x = p2.loo - p2.resid; print(f"h={h} loo - resid AMI: mean {x.mean():.4f} max|d| {x.abs().max():.4f}")
nd = d[d.variant.str.match(r"null\d")]
g = nd.groupby("quarter").agg(ami_mean=("ami", "mean"), ami_lo=("ami", lambda s: s.quantile(.025)), ami_hi=("ami", lambda s: s.quantile(.975)), ami_sd=("ami", "std"),
                              mod_mean=("modularity", "mean"), mod_lo=("modularity", lambda s: s.quantile(.025)), mod_hi=("modularity", lambda s: s.quantile(.975)))
g = g.join(piv[["null_locked", "pearson", "resid"]]); g.to_csv(OUT / "s9_null_draws.csv")
print("\n== 20 shuffled-null draws, 126-day: quarter-level AMI mean %.4f; mean within-quarter 95%% band [%.4f, %.4f]; mean sd %.4f; max draw over all quarters %.4f"
      % (g.ami_mean.mean(), g.ami_lo.mean(), g.ami_hi.mean(), g.ami_sd.mean(), nd.ami.max()))
print("locked single draw AMI mean %.4f; share of quarters where locked draw inside the 20-draw band %.2f" % (g.null_locked.mean(), ((g.null_locked >= g.ami_lo) & (g.null_locked <= g.ami_hi)).mean()))
print("modularity: null %.4f [%.4f, %.4f] vs pearson %.4f resid %.4f" % (g.mod_mean.mean(), g.mod_lo.mean(), g.mod_hi.mean(), d[d.variant == "pearson"].modularity.mean(), d[d.variant == "resid"].modularity.mean()))
print("pearson AMI minus highest null draw, min over quarters: %.4f" % (piv.pearson - nd.groupby("quarter").ami.max()).min())
print("\n== LOO market effect by sector (IES_layer - IES_pearson), 126-day")
t = sd[sd.h == 126].groupby("sector")[["ies_pearson", "ies_resid", "ies_loo", "me_resid", "me_loo"]].mean(); t["diff"] = t.me_loo - t.me_resid; print(t.sort_values("me_resid").round(4).to_string())
print("max |IES_loo - IES_resid| over sector-quarters: %.4f" % (sd.ies_loo - sd.ies_resid).abs().max())
