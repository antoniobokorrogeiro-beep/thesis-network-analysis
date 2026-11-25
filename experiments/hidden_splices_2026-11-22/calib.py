import pandas as pd, numpy as np
s = pd.read_csv("series_unmasked.csv.gz", parse_dates=["date"])
sp = pd.read_csv("../../configs/v2_splice_drops.csv", parse_dates=["from", "to"])
st = ["prof", "l2", "own", "mx", "dbeta", "dvol", "dvlm"]
# robust per-node standardisation: (x - median) / IQR
g = s.groupby("node")
for c in st:
    med = g[c].transform("median"); iqr = g[c].transform(lambda v: v.quantile(.75) - v.quantile(.25))
    s[c + "_z"] = (s[c] - med) / (iqr + 1e-12)
span = g.date.agg(["min", "max"])
b = []
for x in sp.itertuples():
    if x.node not in span.index: continue
    lo, hi = span.loc[x.node]
    if x._2 > lo: b.append((x.node, x._2))
    if x.to < hi: b.append((x.node, x.to + pd.Timedelta(days=1)))
B = pd.DataFrame(b, columns=["node", "bdate"]).drop_duplicates(); print("known boundaries testable:", len(B), "on", B.node.nunique(), "nodes")
# node-level max z per stat; rank of known-splice nodes among all
mxz = g[[c + "_z" for c in st]].max()
for c in st:
    r = mxz[c + "_z"].rank(ascending=False); kn = r.loc[B.node.unique()]
    # date hit: argmax within 15 trading days (~21 cal days) of a boundary
    hits = 0
    for n, d in B.groupby("node").bdate:
        sub = s[s.node == n]; t = sub.loc[sub[c + "_z"].idxmax(), "date"]
        hits += any(abs((t - x).days) <= 21 for x in d)
    print(f"{c:6s} known-node rank median {kn.median():5.0f}  in top50 {int((kn<=50).sum()):2d}  top100 {int((kn<=100).sum()):2d}  argmax at boundary {hits}/{B.node.nunique()}  of {len(r)} nodes")
# combined: mean of z of l2, own, dbeta, dvol at each date
s["comb"] = s[["l2_z", "own_z", "dbeta_z", "dvol_z"]].mean(1)
r = s.groupby("node").comb.max().rank(ascending=False); kn = r.loc[B.node.unique()]
print("comb", kn.median(), int((kn <= 50).sum()), int((kn <= 100).sum())); print(kn.sort_values().to_string())
