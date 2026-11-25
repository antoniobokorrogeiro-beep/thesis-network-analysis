from common import *
out = []
for scheme, h in (("pit", 126), ("pit2023", 126), ("pit2023", 63), ("pit2023", 252)):
    p = pd.read_csv(OUT / f"predict_{scheme}_{h}.csv")
    for layer, g in p.groupby("layer"):
        x = g.dropna(subset=["r2_oos_G"]).sort_values("quarter_t1"); step = {63: 1, 126: 2, 252: 4}[h]
        r = dict(scheme=scheme, horizon=h, layer=layer, targets=len(x), G=x.r2_oos_G.mean(), C=x.r2_oos_C.mean(), GC=x.r2_oos_GC.mean(), L=x.r2_oos_L.mean(), GL=x.r2_oos_GL.mean(), GCL=x.r2_oos_GCL.mean())
        for nm, d in (("inc_GC_G", x.r2_oos_GC - x.r2_oos_G), ("inc_GCL_GL", x.r2_oos_GCL - x.r2_oos_GL)):
            s = d.iloc[::-1].iloc[::step]; r[nm] = d.mean(); r[nm + "_tnw"] = nw_t(d.values); r[nm + "_t_nonoverlap"] = s.mean() / (s.std(ddof=1) / np.sqrt(len(s))); r[nm + "_share_pos"] = (s > 0).mean()
        sc = (g.y_g1_c1 * g.n_g1_c1 + g.y_g0_c1 * g.n_g0_c1) / (g.n_g1_c1 + g.n_g0_c1); ss = (g.y_g1_c1 * g.n_g1_c1 + g.y_g1_c0 * g.n_g1_c0) / (g.n_g1_c1 + g.n_g1_c0)
        r.update(same_comm=sc.mean(), same_sector=ss.mean(), bucket_t=nw_t((sc - ss).values), y_g1c1=g.y_g1_c1.mean(), y_g1c0=g.y_g1_c0.mean(), y_g0c1=g.y_g0_c1.mean(), y_g0c0=g.y_g0_c0.mean(), n_g1c1=g.n_g1_c1.mean(), n_g1c0=g.n_g1_c0.mean(), n_g0c1=g.n_g0_c1.mean())
        out.append(r)
o = pd.DataFrame(out); o.to_csv(OUT / "predict_summary_2023.csv", index=False); pd.set_option("display.width", 250)
print(o[["scheme", "horizon", "layer", "G", "C", "GC", "L", "GL", "GCL", "inc_GC_G", "inc_GC_G_tnw", "inc_GCL_GL", "inc_GCL_GL_tnw", "inc_GCL_GL_share_pos"]].round(4).to_string(index=False))
print(o[["scheme", "horizon", "layer", "same_comm", "same_sector", "bucket_t", "y_g1c1", "y_g1c0", "y_g0c1", "y_g0c0", "n_g1c1", "n_g1c0", "n_g0c1"]].round(3).to_string(index=False))
