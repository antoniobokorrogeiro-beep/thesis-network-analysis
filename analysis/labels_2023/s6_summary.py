from common import *
import glob
L = ["G", "GS", "GB", "GL", "GBL", "GBL3", "GSBL3"]; out = []
for scheme in ("pit", "pit2023"):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(OUT / f"ladder_{scheme}_part*.csv")))]).sort_values("quarter_t1"); d.to_csv(OUT / f"ladder_{scheme}.csv", index=False)
    def inc(a, b, name):
        x = d[a] - d[b]; s = x.iloc[::-1].iloc[::2]
        out.append(dict(scheme=scheme, test=name, r2_bench=d[b].mean(), r2_with=d[a].mean(), gain=x.mean(), t_nw4=nw_t(x.values), t_nonoverlap=s.mean() / (s.std(ddof=1) / np.sqrt(len(s))), share_pos=(s > 0).mean()))
    for m in L: inc(m + "C", m, m)
    inc("GCperm", "G", "placebo: within-sector shuffle over G"); inc("GBCperm", "GB", "placebo: within-sector shuffle over GB"); inc("GCnull", "G", "placebo: shuffled-return communities over G")
    inc("rGC", "rG", "raw target over G"); inc("rGLC", "rGL", "raw target over G+lag"); inc("rGBLC", "rGBL", "raw target over G+bm+lag")
o = pd.DataFrame(out); o.to_csv(OUT / "ladder_summary_2023.csv", index=False); pd.set_option("display.width", 220)
print(o.round(4).to_string(index=False))
