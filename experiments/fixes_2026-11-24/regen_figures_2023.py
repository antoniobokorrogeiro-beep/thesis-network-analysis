"""Thesis figures with the approved 24 Nov numbers (2023 GICS revision, corrected sub-industries, merged tree pairs,
20 null draws, modes 2-10). Reads data/processed/v2/tables_2023 (written by p23.py runs) and out/; writes outputs/v2/figures_2023.
In-image headlines, subtitles and reading notes are dropped: the captions in the thesis carry them.
Usage (repo root): python experiments/fixes_2026-11-24/regen_figures_2023.py"""
import sys, runpy, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import p23                                   # patches labels, sub-industries, C.TAB and C.FIG
from pipeline_v2 import config as C, figures as F, tree as TR
OUT = HERE / "out"; plt = F.plt; T = C.TAB

# ---- no headline, subtitle or reading note; crop the empty band they leave
def head(fig, title, sub, note=None, pad=0.36):
    Hh = fig.get_figheight(); return (Hh - 0.12 - pad) / Hh
def save(fig, stem):
    C.FIG.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 150})): fig.savefig(C.FIG / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.04, **kw)
    plt.close(fig); print("saved", stem)
F.head = head; F.save = save
_text = plt.Figure.text
def text(self, x, y, s, *a, **k):            # drop the side note of Figure 2
    if str(s).startswith("The same picture at the"): return None
    return _text(self, x, y, s, *a, **k)
plt.Figure.text = text

# ---- check tables behind Figure 10 (as experiments/stress_2026-11-18/to_tables.py, steps 4 and 8)
def check_tables():
    coh = pd.read_csv(T / "sector_cohesion.csv"); c = coh[(coh.scheme == "pit") & (coh.horizon == C.CANONICAL)]
    p = c[c.layer == "pearson"].set_index(["sector", "quarter"]); r = c[c.layer == "resid"].set_index(["sector", "quarter"])
    parts = {"cohesion": p.ies, "market_dependence": (r.ies - p.ies).dropna(), "communities": p.k_comm, "top_share": p.top_share}
    D = pd.concat([v.rename("value").reset_index().assign(metric=k) for k, v in parts.items()])[["metric", "sector", "quarter", "value"]]
    D = D.sort_values(["metric", "sector", "quarter"], kind="stable").reset_index(drop=True); D.to_csv(T / "check_sector_series.csv", index=False); rows = []
    for (m, s), g in D.groupby(["metric", "sector"], sort=False):
        x = g.value; cr = g.quarter.isin(C.CRISIS_QUARTERS)
        rows.append(dict(metric=m, sector=s, quarters=len(x), mean=x.mean(), median=x.median(), sd=x.std(), p05=x.quantile(.05), p25=x.quantile(.25), p75=x.quantile(.75),
                         p95=x.quantile(.95), min=x.min(), max=x.max(), median_calm=x[~cr].median(), median_recession=x[cr].median(), recession_quarters=int(cr.sum())))
    pd.DataFrame(rows).to_csv(T / "check_sector_distributions.csv", index=False)
    # signature card inputs from the approved 24 Nov runs
    pd.read_csv(OUT / "card_pit2023.csv").to_csv(T / "card_null.csv", index=False)
    pd.read_csv(OUT / "regime_checks_pit2023.csv").to_csv(T / "regime_checks.csv", index=False)
    cs = pd.read_csv(OUT / "card_summary_compare.csv"); cs[cs.scheme == "pit2023"].to_csv(T / "card_summary.csv", index=False)
    pd.read_csv(OUT / "stock_misfits_2023.csv")   # (check only: the pipeline run gives the same 18 / 22 stocks)

# ---- tree: approved co-membership with pair order merged
def comembership(layer="pearson", min_quarters=TR.MIN_QUARTERS):
    s = pd.read_csv(OUT / f"subind_comembership_2023_fixed_{layer}.csv"); nb = pd.read_csv(OUT / f"tree_neighbours_2023_fixed_{layer}.csv").set_index("sub_industry")
    d = s[s.a == s.b].set_index("a"); keep = list(d.index[d.quarters >= min_quarters]); M = pd.DataFrame(0.0, index=keep, columns=keep)
    for r in s[s.a.isin(keep) & s.b.isin(keep)].itertuples(): M.at[r.a, r.b] = r.comembership; M.at[r.b, r.a] = r.comembership
    return M, nb.sector.reindex(keep)
TR.comembership = comembership

# ---- Figure 4.1: grey band from 20 shuffled-return draws (126-day)
NULL = pd.read_csv(OUT / "s9_null_draws.csv")
_traj = F._traj
def traj(ax, u, h, big=True):
    if h == C.CANONICAL:
        d = F.qdate(NULL.quarter); ax.fill_between(d, NULL.ami_lo, NULL.ami_hi, color="#d9d7d1", lw=0, zorder=1)
        u = u[u.layer != "shuffled"]
        out, last = _traj(ax, u.assign(), h, big)
        out["shuffled"] = dict(last=NULL.ami_mean.iloc[-1], mean=NULL.ami_mean.mean(), p10=NULL.ami_lo.mean(), p90=NULL.ami_hi.mean()); return out, last
    return _traj(ax, u, h, big)
def _traj_safe(ax, u, h, big=True):
    out = {}
    for layer in ("shuffled", "partial", "pearson", "resid"):
        x = u[(u.horizon == h) & (u.layer == layer)].sort_values("quarter")
        if x.empty: continue
        d = F.qdate(x.quarter); v = x.ami_pit_mean
        ax.plot(d, v, color=F.LAYER_COL[layer], lw=(1.35 if big else 0.9) if layer != "shuffled" else 0.8, ls=(0, (3, 2)) if layer == "shuffled" else "-", zorder=3 if layer != "shuffled" else 2)
        out[layer] = dict(last=v.iloc[-1], mean=v.mean(), p10=v.quantile(0.1), p90=v.quantile(0.9))
    F.years(ax, 2 if big else 4); ax.set_ylim(-0.03, 0.62); ax.set_yticks(np.arange(0, 0.61, 0.1 if big else 0.2)); return out, d[-1]
_traj = _traj_safe; F._traj = traj
F.LAYER_LAB["shuffled"] = "Shuffled returns (20 draws)"

# ---- Figure 4.2: TMFG label without "(locked)", modes 2-10 point
V = pd.read_csv(OUT / "s9_variants.csv"); M210 = V[(V.h == 126) & (V.variant == "m2to10")].ami
_fig7 = F.fig7
def fig7():
    orig_ann = plt.Axes.annotate
    def ann(self, s, xy, *a, **k):
        if "residual (locked)" in s:
            s = s.replace("equal-weight market\nresidual (locked)", "market-residual\nlayer")
            r = orig_ann(self, s, xy, *a, **k)
            self.plot(1.0, M210.mean(), "D", ms=3.8, mfc="white", mec=INK, mew=1.0, zorder=6)
            orig_ann(self, f"modes 2–10 only {M210.mean():.3f}", (1.0, M210.mean()), xytext=(1.55, 0.25), fontsize=6.3, color=INK, ha="left", va="center",
                     arrowprops=dict(arrowstyle="-", color=INK, lw=0.6, shrinkA=1, shrinkB=3))
            return r
        return orig_ann(self, s, xy, *a, **k)
    plt.Axes.annotate = ann; _t = plt.Axes.text
    def t(self, x, y, s, *a, **k): return _t(self, x, y, str(s).replace("TMFG, planar (locked)", "TMFG, planar"), *a, **k)
    plt.Axes.text = t
    try: _fig7()
    finally: plt.Axes.annotate = orig_ann; plt.Axes.text = _t
INK, MUTED, FAINT, GRID = F.INK, F.MUTED, F.FAINT, F.GRID

# ---- Figure 4.3: the signature card, three panels, sectors grouped by profile
def fig3():
    d = F.rd("card_null"); cs = F.rd("card_summary").set_index("sector")
    d["ex"] = (d.pearson_ies - d.pearson_ies_null) / (1 - d.pearson_ies_null)
    g = d.groupby("sector").agg(ies=("pearson_ies", "mean"), ies0=("pearson_ies_null", "mean"), ex=("ex", "mean"), k=("pearson_k_comm", "mean"),
                                k0=("pearson_k_comm_null", "mean"), top=("pearson_top_share", "mean"))
    # profiles: cut the sector ranking at its two largest gaps in mean size-neutral cohesion (review 25 Nov 2026; was fixed 0.40/0.70 cut-offs)
    _o = g.ex.sort_values(ascending=False); _cut = (_o - _o.shift(-1)).dropna().nlargest(2).index; _pg, _cur = {}, 0
    for _s in _o.index:
        _pg[_s] = ["Block", "Cohesive but split", "Loose"][_cur]
        if _s in _cut: _cur += 1
    prof = lambda s: _pg[s]
    groups = ["Block", "Cohesive but split", "Loose"]; rows = []
    for gr in groups: rows += [(gr, s) for s in g.sort_values("ex", ascending=False).index if prof(s) == gr]
    ypos, y, gy = {}, 0.0, {}
    for gr in groups:
        mem = [s for p, s in rows if p == gr]; gy[gr] = y
        for s in mem: y -= 1; ypos[s] = y
        y -= 0.8
    fig = plt.figure(figsize=(7.4, 4.6)); bot, top = 0.13, 0.93; L = 0.19; Wp = 0.215; gap = 0.055
    axs = [fig.add_axes([L + i * (Wp + gap), bot, Wp, top - bot]) for i in range(3)]
    for s, yy in ypos.items():
        c = F.tcol(s); a = axs[0]; a.text(-0.04, yy, F.short(s), transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=INK)
        a.plot([g.at[s, "ies0"], g.at[s, "ies"]], [yy, yy], color=FAINT, lw=0.8, zorder=1)
        a.plot(g.at[s, "ies0"], yy, "o", ms=4, mfc="white", mec=MUTED, mew=0.9, zorder=2); a.plot(g.at[s, "ies"], yy, "o", ms=5, color=F.PAL[s], mec="white", mew=0.6, zorder=3)
        a.text(1.03, yy, f"{g.at[s, 'ex']:.2f}", ha="left", va="center", fontsize=6.4, color=INK, transform=a.get_yaxis_transform(), clip_on=False)
        a = axs[1]; m, tt = cs.at[s, "market_effect"], cs.at[s, "t_nw4"]; half = 1.96 * abs(m / tt) if tt else 0
        a.plot([m - half, m + half], [yy, yy], color=c, lw=1.1, alpha=0.45, solid_capstyle="round"); a.plot(m, yy, "o", ms=4.6, color=F.PAL[s], mec="white", mew=0.6, zorder=3)
        a = axs[2]; a.plot([g.at[s, "k"], g.at[s, "k0"]], [yy, yy], color=FAINT, lw=0.8, zorder=1)
        a.plot(g.at[s, "k0"], yy, "o", ms=4, mfc="white", mec=MUTED, mew=0.9, zorder=2); a.plot(g.at[s, "k"], yy, "o", ms=5, color=F.PAL[s], mec="white", mew=0.6, zorder=3)
    for gr in groups:
        axs[0].text(-0.04 - 0.62, gy[gr] - 0.35, gr, transform=axs[0].get_yaxis_transform(), ha="left", va="center", fontsize=7.2, fontweight=600, color=INK, clip_on=False)
        if gr != groups[0]:
            for a in axs: a.axhline(gy[gr] + 0.1, color=FAINT, lw=0.6, zorder=0)
    axs[0].text(1.03, 0.2, "size-\nneutral", ha="left", va="bottom", fontsize=6.0, color=MUTED, transform=axs[0].get_yaxis_transform(), clip_on=False, linespacing=1.1)
    titles = ("Cohesion", "Market effect", "Granularity")
    xl = ("share of links inside the sector", "change in cohesion without the market", "communities spanned")
    lims = ((0, 1.0), (-0.14, 0.14), (0, 15))
    for a, ti, x, lim in zip(axs, titles, xl, lims):
        a.set_yticks([]); a.set_ylim(y + 0.5, 0.2); a.set_xlim(*lim); a.grid(axis="y", visible=False); a.grid(axis="x", visible=True); a.spines["bottom"].set_visible(True)
        a.set_xlabel(x, fontsize=6.6); F.ptitle(a, ti, pad=5)
    axs[1].axvline(0, color=MUTED, lw=0.7, zorder=0)
    save(fig, "fig03_sector_cohesion_interaction")
F.fig3 = fig3

# ---- Figure 4.4 right panel: every stock with host share >= 0.40 (dated labels, 40+ quarters)
_fig8 = F.fig8
def fig8():
    ms = F.rd("stock_misfits"); k = int(((ms.layer == "pearson") & (ms.quarters >= 40) & (ms.host_share >= 0.40)).sum())
    orig_head = pd.DataFrame.head
    def hd(self, n=5):
        if n == 12 and "host_share" in self.columns: return orig_head(self[self.host_share >= 0.40], k)
        return orig_head(self, n)
    pd.DataFrame.head = hd
    _t = plt.Figure.text
    def t(self, x, y, s, *a, **kw): return _t(self, x, y, s.replace("Stocks that live with another sector", "Stocks led by another sector (≥ 40% of quarters)") if isinstance(s, str) else s, *a, **kw)
    plt.Figure.text = t
    _rd = F.rd
    def rd(name):   # sub-industries discontinued in March 2023 keep the sector they had (as in the approved summary)
        x = _rd(name)
        if name == "subindustry_cohesion": x.loc[x.sub_industry == p23.CM.DPOS, "sector"] = p23.CM.IT; x.loc[x.sub_industry == "General Merchandise Stores", "sector"] = p23.CM.CD
        return x
    F.rd = rd
    try: _fig8()
    finally: pd.DataFrame.head = orig_head; plt.Figure.text = _t; F.rd = _rd
F.fig8 = fig8

def nw_t(x, L=4):
    x = np.asarray(x, float); n = len(x); e = x - x.mean(); v = e @ e / n
    for l in range(1, L + 1): v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(v / n)

def check_tables_more():
    """The 18-19 Nov check tables that depend on sector labels, redone or replaced with the approved 24 Nov runs."""
    # sector stability (to_tables.py step 4)
    coh = pd.read_csv(T / "sector_cohesion.csv"); coh = coh[(coh.scheme == "pit") & coh.layer.isin(["pearson", "resid"])]
    lam = pd.read_csv(T / "window_scalars.csv"); lam = lam[lam.horizon == 63].set_index("quarter").lam1_share; rows = []
    for (layer, sec), g in coh[coh.horizon == 63].groupby(["layer", "sector"]):
        s = g.set_index("quarter").ies.sort_index(); h = coh[(coh.horizon == C.CANONICAL) & (coh.layer == layer) & (coh.sector == sec)]
        cr = h.quarter.isin(C.CRISIS_QUARTERS); l = lam.reindex(s.index)
        rows.append(dict(layer=layer, sector=sec, quarters_63=len(s), cv_63=s.std() / s.mean(), ac1_63=s.autocorr(1), rank_corr_lam1_63=s.rank().corr(l.rank()),
                         quarters_126=len(h), ies_126=h.ies.mean(), ies_calm_126=h.ies[~cr].mean(), ies_recession_126=h.ies[cr].mean(), recession_quarters_126=int(cr.sum())))
    pd.DataFrame(rows).to_csv(T / "check_sector_stability.csv", index=False)
    # card under TMFG, MST and threshold (card_filter_check.py with dated 2023 labels)
    R0, meta = p23.load(); out = []
    def coh_(e, best, lab):
        N = len(lab); deg = np.bincount(e.ravel(), minlength=N).astype(float); a, b = lab[e[:, 0]], lab[e[:, 1]]; rows = {}
        for s in sorted({x for x in lab if isinstance(x, str)}):
            m = lab == s
            if m.sum() < 3 or deg[m].sum() == 0: continue
            cm = pd.Series(best[m]).value_counts(); rows[s] = (2 * ((a == s) & (b == s)).sum() / deg[m].sum(), cm.iloc[0] / m.sum())
        return rows
    for f in sorted((C.V2 / "networks/126").glob("*.npz")):
        q = f.stem; z = np.load(f); L = p23.pit(meta, q)
        srcs = {"tmfg": (z["nodes"], z["pearson_edges"], z["pearson_parts"], z["pearson_q"])}
        for v in ("mst", "thr"):
            x = np.load(C.V2 / "networks_ext" / v / f"{q}.npz"); srcs[v] = (x["nodes"], x["edges"], x["parts"], x["q"])
        for v, (nodes, e, parts, qual) in srcs.items():
            lab = L.reindex(nodes).to_numpy(object)
            for s, (ies, top) in coh_(e, parts[int(np.argmax(qual))], lab).items(): out.append((q, v, s, ies, top))
    pd.DataFrame(out, columns=["quarter", "filter", "sector", "ies", "top_share"]).to_csv(T / "check_card_filters.csv", index=False)
    # forecast ladder and placebos (s6 runs with 2023 labels and corrected sub-industries)
    d = pd.read_csv(OUT / "ladder_pit2023.csv").sort_values("quarter_t1"); pm = pd.read_csv(T / "check_predict_models.csv").set_index("quarter_t")
    dd = d.set_index("quarter_t")
    for c in dd.columns:
        if c in pm.columns: pm[c] = dd[c].reindex(pm.index)
    pm.reset_index().to_csv(T / "check_predict_models.csv", index=False)
    pc = pd.read_csv(T / "check_predict_increments.csv")
    for i, r in pc.iterrows():
        a, b = [x.strip() for x in r.increment.split(" - ")]
        if a in d.columns and b in d.columns:
            x = (d[a] - d[b]).reset_index(drop=True); s_ = x.iloc[::-1].iloc[::2]
            pc.loc[i, ["mean", "t_nw4", "nonoverlap_n", "t_nonoverlap", "share_pos"]] = [x.mean(), nw_t(x.values), len(s_), s_.mean() / (s_.std(ddof=1) / np.sqrt(len(s_))), (s_ > 0).mean()]
            pc.loc[i, "round"] = 2023
    pc.to_csv(T / "check_predict_increments.csv", index=False)
    # stock level (s5 run with 2023 labels)
    pd.read_csv(OUT / "stock_level_2023.csv").sort_values("quarter").to_csv(T / "check_stock_level.csv", index=False)

_fig9 = F.fig9
def fig9():
    F.SUBSHORT["Independent Power Producers & Energy Traders"] = "IPPs & energy traders"
    _t = plt.Figure.text
    def t(self, x, y, s, *a, **k):
        if x == 0.79: x = 0.885
        elif x == 0.81: x, s = 0.905, F.short(s)
        return _t(self, x, y, s, *a, **k)
    plt.Figure.text = t
    try: _fig9()
    finally: plt.Figure.text = _t
F.fig9 = fig9

# Figure 4.7: the 2023 movers keep their old labels until 2023Q1, so the gap is not zero after 2018 (review 25 Nov 2026)
_fig4 = F.fig4
def fig4():
    _t = plt.Axes.text
    def t(self, x, y, s, *a, **k):
        if s == "labels identical from here": s = "only the 2023 movers differ from here"
        return _t(self, x, y, s, *a, **k)
    _yl, _yt = plt.Axes.set_ylim, plt.Axes.set_yticks
    def yl(self, *a, **k):                    # the 2016Q3-2018Q3 gap is about -0.016: widen the axis so it is not clipped
        if a[:2] == (-0.012, 0.06): a = (-0.03, 0.06)
        return _yl(self, *a, **k)
    def yt(self, ticks, *a, **k):
        if list(ticks) == [0, 0.02, 0.04, 0.06]: ticks = [-0.02, 0, 0.02, 0.04, 0.06]
        return _yt(self, ticks, *a, **k)
    plt.Axes.text, plt.Axes.set_ylim, plt.Axes.set_yticks = t, yl, yt
    try: _fig4()
    finally: plt.Axes.text, plt.Axes.set_ylim, plt.Axes.set_yticks = _t, _yl, _yt
F.fig4 = fig4

if __name__ == "__main__":
    F.style(); check_tables(); check_tables_more()
    if sys.argv[1:] == ["tables"]: sys.exit()
    names = sys.argv[1:] or ["1", "2", "3", "4", "5a", "5b", "6", "7", "8", "9", "10"]
    for n in names: getattr(F, f"fig{n}")() if n not in ("3", "7", "8") else {"3": fig3, "7": fig7, "8": fig8}[n]()
    if not sys.argv[1:]:
        sys.argv = ["x", str(C.ROOT), str(C.FIG)]; runpy.run_path(str(C.ROOT / "experiments/fixes_2026-11-24/fig_schematics_2023.py"))
        sys.argv = ["x", str(C.ROOT), str(C.FIG / "fig_lit_filters")]; runpy.run_path(str(C.ROOT / "experiments/checks_2026-11-23/fig_lit_filters.py"))
