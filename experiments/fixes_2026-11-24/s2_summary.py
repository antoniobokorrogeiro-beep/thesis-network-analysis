from common import *
import glob
out = []
for scheme in ("pit", "pit2023"):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / f"card_{scheme}_part*.csv")))]).sort_values(["sector", "quarter"]); d.to_csv(OUT / f"card_{scheme}.csv", index=False)
    d["sn"] = (d.pearson_ies - d.pearson_ies_null) / (1 - d.pearson_ies_null)
    for s, g in d.groupby("sector"):
        me = g.market_effect.to_numpy()
        out.append(dict(scheme=scheme, sector=s, quarters=len(g), n=g.n.mean(), ies=g.pearson_ies.mean(), size_neutral=g.sn.mean(), share_above_p99=(g.pearson_ies > g.pearson_ies_p99).mean(),
                        k_comm=g.pearson_k_comm.mean(), k_ratio=(g.pearson_k_comm / g.pearson_k_comm_null).mean(), top_share=g.pearson_top_share.mean(),
                        market_effect=me.mean(), t_nw4=nw_t(me), t_nonoverlap=nw_t(me[::-1][::2], 0)))
o = pd.DataFrame(out); o.to_csv(OUT / "card_summary_compare.csv", index=False)
w = o.pivot(index="sector", columns="scheme", values=["size_neutral", "ies", "k_ratio", "top_share", "market_effect", "t_nw4", "share_above_p99"]).round(3)
print(w.sort_values(("size_neutral", "pit2023"), ascending=False).to_string())
