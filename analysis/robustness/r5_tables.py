"""R5: filter rank correlations (Table A.14), sector betas (source for the 1.24 / 0.54 in Chapter 4), the 63-day stability
table (Table A.17), and a check that every co-membership probability P(A,B) lies in [0, 1]."""
from rcommon import *
pd.set_option("display.width", 250); TAB = Path("../../data/processed/v2/tables")
f = pd.read_csv(TAB / "check_card_filters.csv"); g = f.groupby(["filter", "sector"])[["ies", "top_share"]].mean().unstack(0)
print(g.round(3).to_string())
for col in ("ies", "top_share"):
    for other in ("mst", "thr"):
        print(col, "tmfg vs", other, round(spearman(g[col]["tmfg"], g[col][other]), 3))
# quarter-level rank agreement
qr = []
for (q, fl), d in f.groupby(["quarter", "filter"]): pass
for q, d in f.groupby("quarter"):
    p = d.pivot(index="sector", columns="filter", values="ies").dropna()
    qr.append(dict(quarter=q, mst=spearman(p.tmfg, p.mst), thr=spearman(p.tmfg, p.thr)))
qr = pd.DataFrame(qr); print("median quarterly rank corr IES:", qr[["mst", "thr"]].median().round(3).to_dict())
# betas: calm vs recession, 126-day, mean over quarters of the sector mean beta
b = pd.read_csv(TAB / "sector_beta.csv"); b = b[b.horizon == 126]; b["rec"] = b.quarter.isin(CR)
B = b.groupby(["sector", "rec"]).mean_beta.mean().unstack(); B.columns = ["calm", "recession"]
B["all"] = b.groupby("sector").mean_beta.mean(); B["dist_from_1_calm"] = (B.calm - 1).abs()
print(B.sort_values("dist_from_1_calm", ascending=False).round(2).to_string()); B.to_csv(OUT / "sector_betas.csv")
print("beta table uses", b.quarter.nunique(), "quarters; labels: check sector names", sorted(b.sector.unique())[:3])
s = pd.read_csv(TAB / "check_sector_stability.csv"); print(s[s.layer == "pearson"][["sector", "quarters_63", "cv_63", "ac1_63"]].round(3).to_string(index=False))
c = pd.read_csv(TAB / "subind_comembership.csv"); print(c.columns.tolist()); num = c.select_dtypes("number")
print("co-membership min/max per numeric column:"); print(num.agg(["min", "max"]).round(3).to_string())
