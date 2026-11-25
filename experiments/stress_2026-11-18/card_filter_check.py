"""Does the sector cohesion ranking (signature card) depend on the filter? TMFG vs MST vs threshold, 126-day Pearson, PIT labels.
Exploratory, not locked. Usage: python experiments/stress_2026-11-18/card_filter_check.py"""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; V2 = ROOT / "data/processed/v2"
meta = pd.read_csv(V2 / "node_metadata.csv"); n = meta[meta.kept].set_index("node")
def pit(q):
    lab = n["sector_static"].copy()
    if q < "2016Q3": lab[lab == "Real Estate"] = "Financials"
    if q < "2018Q4":
        cs = lab == "Communication Services"; lab[cs] = n.loc[cs, "cs_legacy_sector"]
    return lab
def coh(nodes, e, best, lab):
    N = len(nodes); deg = np.bincount(e.ravel(), minlength=N).astype(float); a, b = lab[e[:, 0]], lab[e[:, 1]]; rows = {}
    for s in sorted({x for x in lab if isinstance(x, str)}):
        m = lab == s
        if m.sum() < 3 or deg[m].sum() == 0: continue
        cm = pd.Series(best[m]).value_counts()
        rows[s] = (2 * ((a == s) & (b == s)).sum() / deg[m].sum(), cm.iloc[0] / m.sum())
    return rows
out = []
for f in sorted((V2 / "networks/126").glob("*.npz")):
    q = f.stem; z = np.load(f); L = pit(q)
    srcs = {"tmfg": (z["nodes"], z["pearson_edges"], z["pearson_parts"], z["pearson_q"])}
    for v in ("mst", "thr"):
        x = np.load(V2 / "networks_ext" / v / f"{q}.npz"); srcs[v] = (x["nodes"], x["edges"], x["parts"], x["q"])
    for v, (nodes, e, parts, qual) in srcs.items():
        lab = L.reindex(nodes).to_numpy(object)
        for s, (ies, top) in coh(nodes, e, parts[int(np.argmax(qual))], lab).items(): out.append((q, v, s, ies, top))
d = pd.DataFrame(out, columns=["quarter", "filter", "sector", "ies", "top_share"])
d.to_csv(ROOT / "experiments/stress_2026-11-18/out/card_filter_check.csv", index=False)
m = d.groupby(["sector", "filter"]).ies.mean().unstack().round(3); t = d.groupby(["sector", "filter"]).top_share.mean().unstack().round(3)
print(m.sort_values("tmfg", ascending=False).to_string()); print(t.sort_values("tmfg", ascending=False).to_string())
sp = lambda a, b: a.rank().corr(b.rank())
print("rank corr of sector means, ies: tmfg-mst", round(sp(m.tmfg, m.mst), 3), "tmfg-thr", round(sp(m.tmfg, m.thr), 3), "| top_share tmfg-mst", round(sp(t.tmfg, t.mst), 3))
pq = d.pivot_table(index=["quarter", "sector"], columns="filter", values="ies").reset_index()
r = pq.groupby("quarter").apply(lambda g: pd.Series({"mst": sp(g.tmfg, g.mst), "thr": sp(g.tmfg, g.thr)}))
print("per-quarter rank corr (mean, min, share>0.7):", r.mean().round(3).to_dict(), r.min().round(3).to_dict(), (r > 0.7).mean().round(2).to_dict())
