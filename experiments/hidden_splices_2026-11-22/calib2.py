import pandas as pd, numpy as np, sys
mode = sys.argv[1] if len(sys.argv) > 1 else "unmasked"
d = pd.read_csv(f"nbr_{mode}.csv.gz", parse_dates=["date"])
sp = pd.read_csv("../../configs/v2_splice_drops.csv", parse_dates=["from", "to"])
span = d.groupby("node").date.agg(["min", "max"])
raw = pd.read_csv("in/all_price_chunks_and_rescue.csv", parse_dates=["date"], usecols=["entity_id", "date", "return_daily"])
b = []
for x in sp.itertuples():
    e = int(x.node.split("_")[0]); r = raw[raw.entity_id == e].set_index("date").return_daily.sort_index()
    for bd in ([x._2] if x._2 > r.index[0] else []) + ([r.index[r.index > x.to][0]] if (r.index > x.to).any() else []):
        b.append((x.node, bd, r.get(bd, np.nan)))
B = pd.DataFrame(b, columns=["node", "bdate", "ret_on_boundary"]); print(B.to_string())
top = d.loc[d.groupby("node").z.idxmax()].set_index("node"); top["rank"] = top.z.rank(ascending=False)
print("nodes scored:", len(top))
res = []
for n, g in B.groupby("node"):
    if n not in top.index: res.append((n, None, None, None, None)); continue
    sub = d[d.node == n]; near = [sub[(sub.date - x).abs() <= pd.Timedelta(days=45)].z.max() for x in g.bdate]
    res.append((n, top.loc[n, "rank"], top.loc[n, "z"], top.loc[n, "date"].date(), np.nanmax(near) if len(near) else None))
print(pd.DataFrame(res, columns=["node", "rank_of_node_max", "max_z", "max_date", "z_near_boundary"]).sort_values("rank_of_node_max").to_string())
print("z quantiles of node max over all nodes:", top.z.quantile([.5, .9, .95, .99]).round(2).to_dict())
