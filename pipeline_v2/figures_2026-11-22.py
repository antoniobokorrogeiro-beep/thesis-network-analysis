"""Stage D: thesis figures (vector PDF + PNG preview). One message per figure: the headline states the finding, the line under it says
what is plotted, labels sit on the data. Light style: thin marks, hairline grid, no boxes. Everything is read from
data/processed/v2/tables (run pipeline_v2.snapshots first).   Usage: python -m pipeline_v2.figures [1 2 3 4 5 6 7 8 9 10]
(Figure 10 reads check_sector_series.csv and check_sector_distributions.csv: run experiments/stress_2026-11-18/to_tables.py first.)"""
import sys, glob, textwrap, numpy as np, pandas as pd, matplotlib
from pathlib import Path
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from . import config as C
sys.path.insert(0, str(C.ROOT))
from src.figure_style import SECTOR_PALETTE

LAYER_COL = {"pearson": "#2a78d6", "resid": "#eb6834", "partial": "#1baf7a", "shuffled": "#a3a19b"}
LAYER_LAB = {"pearson": "Pearson", "resid": "Market mode removed", "partial": "Ledoit-Wolf partial", "shuffled": "Shuffled-returns null"}
INK, MUTED, FAINT, GRID, BAND = "#1c1c1a", "#6f6d68", "#b3b1ab", "#ecebe7", "#f4f3ef"
SHORT = {"Communication Services": "Comm. Services", "Consumer Discretionary": "Cons. Discretionary", "Consumer Staples": "Cons. Staples",
         "Information Technology": "Info. Technology", C.TELECOM: "Telecom"}
PAL = dict(SECTOR_PALETTE); PAL[C.TELECOM] = PAL["Communication Services"]
DARK = {"Energy": "#3f9a3a", "Utilities": "#d9546c", "Real Estate": "#6b6460", "Information Technology": "#b8960c", "Industrials": "#3f8f8a", "Financials": "#8a4f7d"}   # readable text/line versions of pale hues
RECESSIONS = [("2007-12-01", "2009-06-30", "GFC"), ("2020-02-01", "2020-04-30", "COVID")]
SECTOR_ORDER = ["Utilities", "Energy", "Real Estate", "Financials", "Information Technology", "Industrials", "Consumer Discretionary", "Consumer Staples", "Health Care", "Materials",
                "Communication Services", C.TELECOM]   # most to least compact (Pearson internal edge share)
H = C.CANONICAL

def style():
    for pat in ("/usr/share/fonts/opentype/inter/Inter-*.otf", str(Path.home() / "Library/Fonts/Inter*.otf"), "/Library/Fonts/Inter*.otf"):
        for f in glob.glob(pat): font_manager.fontManager.addfont(f)
    have = {f.name for f in font_manager.fontManager.ttflist}; fam = [f for f in ("Inter", "Helvetica Neue", "Arial") if f in have] + ["DejaVu Sans"]
    plt.rcParams.update({"font.family": fam, "font.size": 7.5, "pdf.fonttype": 3, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False, "axes.edgecolor": FAINT, "axes.linewidth": 0.6, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
                         "axes.labelsize": 7.3, "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False})

def rd(name): return pd.read_csv(C.TAB / f"{name}.csv")
def qdate(q): return pd.PeriodIndex(q, freq="Q").to_timestamp(how="end").normalize()
def short(s): return SHORT.get(s, s)
def tcol(s): return DARK.get(s, PAL.get(s, INK))

def head(fig, title, sub, note=None, pad=0.36):
    """Headline (the finding), one line on what is plotted, optional reading note at the bottom.
    Returns the figure fraction where the plot area should start (header height plus `pad` inches for panel titles)."""
    Hh, Wd = fig.get_figheight(), fig.get_figwidth(); wrap = lambda t, n: "\n".join(textwrap.wrap(t, width=int(n)))
    t = wrap(title, Wd * 11.3); u = wrap(sub, Wd * 17.5); y = Hh - 0.09
    fig.text(0.012, y / Hh, t, fontsize=11, fontweight=600, color=INK, va="top", ha="left", linespacing=1.2); y -= 0.19 * (t.count("\n") + 1) + 0.05
    fig.text(0.012, y / Hh, u, fontsize=7.6, color=MUTED, va="top", ha="left", linespacing=1.35); y -= 0.142 * (u.count("\n") + 1)
    if note: fig.text(0.012, 0.07 / Hh, wrap(note, Wd * 20), fontsize=6.7, color=MUTED, va="bottom", ha="left", linespacing=1.35)
    return (y - pad) / Hh

def save(fig, stem):
    C.FIG.mkdir(parents=True, exist_ok=True); fig.savefig(C.FIG / f"{stem}.pdf"); fig.savefig(C.FIG / f"{stem}.png", dpi=150); plt.close(fig); print("saved", stem)

def shade(ax, label=True, y=0.965):
    for a, b, name in RECESSIONS:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=BAND, lw=0, zorder=0)
        if label: ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, y, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.6, color=MUTED)

def years(ax, step=2):
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(step)); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y")); ax.margins(x=0); ax.spines["bottom"].set_visible(True)

def ptitle(ax, text, **kw):
    ax.set_title(text, loc="left", fontsize=7.8, fontweight=500, color=INK, pad=kw.pop("pad", 6), **kw)

def spread(ys, gap):
    """Move label positions apart so that no two are closer than gap (keeps order)."""
    order = np.argsort(ys); out = np.array(ys, float)
    for _ in range(300):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            d = out[b] - out[a]
            if d < gap: out[a] -= (gap - d) / 2; out[b] += (gap - d) / 2; moved = True
        if not moved: break
    return out

# ---------------------------------------------------------------- Figure 1: layers by window
def fig1():
    u = rd("unit_summary"); fig = plt.figure(figsize=(7.4, 4.0)); m252 = u[u.horizon == 252].groupby("layer").ami_pit_mean.mean()
    top = head(fig, "The sector signal grows with the window and survives removal of the market mode. Full conditioning erases it.",
               "Three definitions of dependence and a shuffled-returns null, filtered to TMFG networks, 2004-2024. Line: mean over quarters. Band: 10th to 90th percentile of quarters. Sectors are point-in-time GICS.",
               f"Reading: at 252 days the market-mode-removed layer overtakes Pearson ({m252['resid']:.2f} against {m252['pearson']:.2f}). The partial layer stays near the null in AMI, although its edges are still about twice as sector-biased as chance.")
    axes = fig.subplots(1, 2, gridspec_kw=dict(left=0.055, right=0.80, top=top, bottom=0.80 / 4.0, wspace=0.26)); x = np.arange(3)
    for ax, col, ttl, step in ((axes[0], "ami_pit_mean", "Agreement of communities with sectors (AMI)", 0.022), (axes[1], "within_sector_pit", "Share of network edges inside a sector", 0.03)):
        st = {l: [u[(u.layer == l) & (u.horizon == h)][col] for h in C.HORIZONS] for l in ("pearson", "resid", "partial", "shuffled")}; mean = {l: [v.mean() for v in st[l]] for l in st}
        for layer in ("shuffled", "partial", "pearson", "resid"):
            c = LAYER_COL[layer]
            if layer == "shuffled": ax.plot(x, mean[layer], color=c, lw=1.0, ls=(0, (4, 3)), zorder=2); continue
            ax.fill_between(x, [v.quantile(0.1) for v in st[layer]], [v.quantile(0.9) for v in st[layer]], color=c, alpha=0.09, lw=0, zorder=1)
            ax.plot(x, mean[layer], color=c, lw=1.4, zorder=3); ax.plot(x, mean[layer], "o", ms=3.8, mfc="white", mec=c, mew=1.2, zorder=4)
            other = {"pearson": "resid", "resid": "pearson"}.get(layer)
            for i in range(3):
                up = True if other is None else mean[layer][i] >= mean[other][i]
                ax.text(x[i], mean[layer][i] + (step if up else -step), f"{mean[layer][i]:.2f}", ha="center", va="bottom" if up else "top", fontsize=6.6, color=c, fontweight=500, zorder=5)
        if ax is axes[1]:
            keys = ("shuffled", "partial", "pearson", "resid"); ys = spread([mean[k][-1] for k in keys], 0.075)
            for k, y in zip(keys, ys):
                ax.text(2.16, y, LAYER_LAB[k] if k != "shuffled" else "Shuffled returns\n(random mixing)", color=LAYER_COL[k] if k != "shuffled" else MUTED, fontsize=7.4, fontweight=500, va="center", ha="left", clip_on=False, linespacing=1.15)
        ax.set_xticks(x); ax.set_xticklabels(["63 days", "126 days", "252 days"]); ax.set_xlim(-0.18, 2.12); ax.set_xlabel("estimation window"); ptitle(ax, ttl)
    axes[0].set_ylim(-0.04, 0.6); axes[1].set_ylim(0, 0.82)
    save(fig, "fig01_construction_layer_grid")

# ---------------------------------------------------------------- Figure 2: alignment through time
def _traj(ax, u, h, big=True):
    out = {}
    for layer in ("shuffled", "partial", "pearson", "resid"):
        x = u[(u.horizon == h) & (u.layer == layer)].sort_values("quarter"); d = qdate(x.quarter); v = x.ami_pit_mean
        ax.plot(d, v, color=LAYER_COL[layer], lw=(1.35 if big else 0.9) if layer != "shuffled" else 0.8, ls=(0, (3, 2)) if layer == "shuffled" else "-", zorder=3 if layer != "shuffled" else 2)
        out[layer] = dict(last=v.iloc[-1], mean=v.mean(), p10=v.quantile(0.1), p90=v.quantile(0.9))
    years(ax, 2 if big else 4); ax.set_ylim(-0.03, 0.62); ax.set_yticks(np.arange(0, 0.61, 0.1 if big else 0.2))
    return out, d[-1]

def fig2():
    u = rd("unit_summary"); fig = plt.figure(figsize=(7.4, 5.9)); day = pd.Timedelta(days=1)
    top = head(fig, "Removing the market mode does not remove the sector signal",
               "Agreement (AMI) between Leiden communities and point-in-time GICS sectors in quarterly TMFG networks, 82 quarters, 2004-2024. Each point is the mean of 20 community runs. Shaded: NBER recessions.",
               "Reading: orange and blue move together, far above the null. Green, which conditions every pair on all other stocks, stays near it. The lows are 2007 and the COVID quarter, not the depth of the 2008-09 recession.")
    gs = fig.add_gridspec(2, 2, height_ratios=[2.4, 1], left=0.06, right=0.745, top=top, bottom=0.60 / 5.9, hspace=0.34, wspace=0.12)
    ax = fig.add_subplot(gs[0, :]); shade(ax); st, last = _traj(ax, u, H); keys = ("shuffled", "partial", "pearson", "resid"); xm = {"pearson": 150, "resid": 260, "partial": 150, "shuffled": 150}
    for k, y in zip(keys, spread([st[k]["mean"] for k in keys], 0.078)):
        c = LAYER_COL[k]; xr = last + xm[k] * day
        if k != "shuffled": ax.plot([xr, xr], [st[k]["p10"], st[k]["p90"]], color=c, lw=1.0, clip_on=False, solid_capstyle="round"); ax.plot([xr], [st[k]["mean"]], "o", ms=3.6, mfc="white", mec=c, mew=1.1, clip_on=False, zorder=5)
        ax.text(last + 420 * day, y + 0.012, LAYER_LAB[k], fontsize=7.4, fontweight=500, color=c if k != "shuffled" else MUTED, va="center", ha="left", clip_on=False)
        ax.text(last + 420 * day, y - 0.016, f"mean {st[k]['mean']:.2f}" + (f", range {st[k]['p10']:.2f} to {st[k]['p90']:.2f}" if k != "shuffled" else ""), fontsize=6.4, color=MUTED, va="center", ha="left", clip_on=False)
    ax.text(last + 150 * day, 0.60, "mean and 10th to 90th\npercentile of quarters", fontsize=6.2, color=MUTED, va="top", ha="left", clip_on=False, linespacing=1.3)
    ax.set_ylabel("AMI, communities vs sectors"); ptitle(ax, "126-day window")
    for j, h in enumerate((63, 252)):
        a = fig.add_subplot(gs[1, j]); shade(a, label=False); e, _ = _traj(a, u, h, big=False); ptitle(a, f"{h}-day window", pad=5)
        for i, k in enumerate(("resid", "pearson", "partial")): a.text(0.42 + 0.15 * i, 1.04, f"{e[k]['mean']:.2f}", transform=a.transAxes, fontsize=7.6, fontweight=600, color=LAYER_COL[k], va="bottom", ha="left")
        if j: a.set_yticklabels([])
    fig.text(0.765, gs[1, 1].get_position(fig).y0 + 0.07, "The same picture at the\nother two windows.\nColoured numbers are\nthe means.", fontsize=6.8, color=MUTED, va="center", ha="left", linespacing=1.4)
    save(fig, "fig02_ami_trajectories")

# ---------------------------------------------------------------- Figure 3: how sectors move and reconnect in recessions
LAB_OFF = {"Utilities": (0, 9, "center"), "Energy": (-8, -1, "right"), "Real Estate": (7, 0, "left"), "Financials": (0, 12, "center"), "Information Technology": (-8, 6, "right"), "Industrials": (8, -9, "left"),
           "Consumer Discretionary": (9, -3, "left"), "Consumer Staples": (0, -11, "center"), "Health Care": (10, -10, "left"), "Materials": (9, -2, "left"), "Communication Services": (-8, -3, "right")}

def fig3():
    coh = rd("sector_cohesion"); coh = coh[(coh.horizon == H) & (coh.layer == "pearson") & (coh.scheme == "static")]; sb = rd("sector_beta"); crisis = set(C.CRISIS_QUARTERS)
    it = rd("interaction_calm_crisis"); it = it[(it.horizon == H) & (it.layer == "pearson") & (it.definition == "nber") & (it.a != it.b)]
    summ = rd("interaction_summary"); summ = summ[(summ.horizon == H) & (summ.layer == "pearson") & (summ.definition == "nber")].set_index("kind")
    fig = plt.figure(figsize=(7.4, 5.0))
    top = head(fig, "In recessions Real Estate and Financials turn cyclical together, and links appear between sectors that normally stand apart",
               "Left: each GICS sector placed by its average market beta and by the share of its network links that stay inside it, in calm quarters (ring) and in NBER recession quarters (dot). Right: the sector pairs whose links change most. Pearson layer, 126-day window, current GICS labels.",
               f"Reading: {(~pd.Series(coh.quarter.unique()).isin(crisis)).sum()} calm and {pd.Series(coh.quarter.unique()).isin(crisis).sum()} recession quarters. Links inside a sector fall from {summ.at['within_sector', 'lift_calm']:.1f} to {summ.at['within_sector', 'lift_crisis']:.1f} times chance; links between sectors rise from {summ.at['between_sectors', 'lift_calm']:.2f} to {summ.at['between_sectors', 'lift_crisis']:.2f}.", pad=0.34)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], left=0.065, right=0.90, top=top, bottom=0.72 / 5.0, wspace=0.78)
    ax = fig.add_subplot(gs[0]); P = {}
    for reg in ("calm", "crisis"):
        m = (lambda q: q.isin(crisis)) if reg == "crisis" else (lambda q: ~q.isin(crisis))
        P[reg] = pd.DataFrame(dict(x=sb[m(sb.quarter)].groupby("sector").mean_beta.mean(), y=coh[m(coh.quarter)].groupby("sector").ies.mean(), n=coh[m(coh.quarter)].groupby("sector").n.mean())).dropna()
    for s in P["calm"].index:
        a, b = P["calm"].loc[s], P["crisis"].loc[s]; c = tcol(s); big = abs(b.x - a.x) > 0.15
        ax.annotate("", xy=(b.x, b.y), xytext=(a.x, a.y), arrowprops=dict(arrowstyle="-", color=c, lw=1.5 if big else 0.9, alpha=1 if big else 0.75, shrinkA=2.2, shrinkB=0), zorder=2)
        ax.plot(a.x, a.y, "o", ms=4.4, mfc="white", mec=c, mew=1.0, zorder=3); ax.scatter(b.x, b.y, s=b.n * 0.75, color=PAL[s], edgecolors="white", linewidths=0.8, zorder=4)
        dx, dy, ha = LAB_OFF[s]; ax.annotate(short(s), xy=(b.x, b.y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=6.9, color=INK, fontweight=600 if big else 400, zorder=5)
    ax.axvline(1, color=GRID, lw=0.6, zorder=1); ax.set_xlim(0.42, 1.58); ax.set_ylim(0.16, 0.905); ax.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4]); ax.spines["bottom"].set_visible(True)
    ax.set_xlabel("market beta of the sector"); ax.set_ylabel("share of the sector's links that stay inside it")
    for xx, yy, t, ha in ((0.44, 0.885, "compact, defensive", "left"), (1.56, 0.885, "compact, cyclical", "right"), (0.44, 0.175, "diffuse, defensive", "left"), (1.56, 0.175, "diffuse, cyclical", "right")):
        ax.text(xx, yy, t, fontsize=6.3, color=FAINT, ha=ha, va="center", style="italic")
    ax.plot([0.47], [0.305], "o", ms=4.4, mfc="white", mec=MUTED, mew=1.0); ax.plot([0.47, 0.55], [0.305, 0.305], color=MUTED, lw=0.9); ax.scatter([0.55], [0.305], s=26, color=MUTED, edgecolors="white", linewidths=0.8, zorder=4)
    ax.text(0.575, 0.305, "calm to recession\n(dot area: stocks)", fontsize=6.3, color=MUTED, va="center", linespacing=1.25)
    ptitle(ax, "Where each sector sits, and where it moves")
    ax = fig.add_subplot(gs[1]); mv = pd.concat([it.nlargest(6, "diff_lift"), it.nsmallest(6, "diff_lift").iloc[::-1]]).reset_index(drop=True); n = len(mv)
    up, down = LAYER_COL["resid"], "#7f8ea3"
    for i, r in mv.iterrows():
        y = n - 1 - i + (0.35 if i < 6 else -0.35); c = up if r.diff_lift > 0 else down
        ax.plot([r.lift_calm, r.lift_crisis], [y, y], color=c, lw=1.3, solid_capstyle="round", zorder=2)
        ax.plot(r.lift_calm, y, "o", ms=4.2, mfc="white", mec=c, mew=1.0, zorder=3); ax.plot(r.lift_crisis, y, "o", ms=4.6, mfc=c, mec="white", mew=0.7, zorder=4)
        lo, hi = sorted((r.lift_calm, r.lift_crisis)); ax.text(*((lo, y + 0.36, f"{lo:.2f}") if lo < 0.15 else (lo - 0.035, y, f"{lo:.2f}")), fontsize=6, color=MUTED, ha="center" if lo < 0.15 else "right", va="center"); ax.text(hi + 0.035, y, f"{hi:.2f}", fontsize=6, color=MUTED, ha="left", va="center")
        ax.text(-0.02, y, f"{short(r.a)} – {short(r.b)}", transform=ax.get_yaxis_transform(), fontsize=6.6, color=INK, ha="right", va="center")
    ax.axvline(1, color=FAINT, lw=0.7, ls=(0, (3, 2)), zorder=1); ax.text(1.0, n - 0.05, "chance", fontsize=6.2, color=MUTED, ha="center", va="bottom")
    ax.text(1.27, n - 1 - 2.5 + 0.35, "more links in\nrecessions", fontsize=6.4, color=up, ha="left", va="center", linespacing=1.25, clip_on=False); ax.text(1.27, 2.5 - 0.35, "fewer", fontsize=6.4, color=down, ha="left", va="center", clip_on=False)
    ax.set_xlim(0, 1.25); ax.set_ylim(-0.95, n + 0.2); ax.set_yticks([]); ax.grid(False); ax.set_xticks([0, 0.5, 1.0]); ax.spines["bottom"].set_visible(True); ax.set_xlabel("links between the two sectors, relative to chance")
    ptitle(ax, "Sector pairs whose links change most", x=-0.80)
    save(fig, "fig03_sector_cohesion_interaction")

# ---------------------------------------------------------------- Figure 4: reclassification events
def fig4():
    t = rd("event_trajectories"); t = t[(t.horizon == H) & (t.layer == "pearson")]; u = rd("unit_summary"); u = u[u.horizon == H]
    ser = lambda nm: t[t.series == nm].sort_values("quarter").pipe(lambda x: (qdate(x.quarter), x.value.values))
    et = rd("event_tests"); et = et[(et.layer == "pearson") & (et.window_quarters == 8) & (~et.exclude_covid)].set_index(["event", "series"])
    ev = lambda e, s_: f"8 quarters before {et.at[(e, s_), 'pre_mean']:.3f},\nafter {et.at[(e, s_), 'post_mean']:.3f} (p = {et.at[(e, s_), 'welch_p']:.2f})"
    ta = rd("taxonomy_anticipation"); ta = ta[(ta.horizon == H) & (ta.layer == "pearson") & (ta.period == "pre_2016Q3")].iloc[0]; nq = int(ta.n_quarters); nhi = int(round(ta.share_static_higher * nq))
    fig = plt.figure(figsize=(7.4, 5.7))
    top = head(fig, "The market grouped REITs long before GICS did. Communication Services got a label but did not become a block.",
               "Groups are fixed by current GICS membership and followed through the dates on which GICS created each sector. Pearson layer, 126-day window, quarterly. Shaded: NBER recessions.",
               "Reading: the REIT line is high and does not jump in 2016. The Communication Services line is low and does not rise in 2018. Below, the gap closes exactly when the official labels catch up.")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1], left=0.06, right=0.80, top=top, bottom=0.58 / 5.7, hspace=0.36)
    e16, e18 = pd.Timestamp("2016-08-31"), pd.Timestamp("2018-09-28"); day = pd.Timedelta(days=1); cRE, cCS = tcol("Real Estate"), PAL["Communication Services"]
    ax = fig.add_subplot(gs[0]); shade(ax, label=False)
    for nm, c, lab in (("RE_ies", cRE, "Today's REITs"), ("CS_ies", cCS, "Today's Communication\nServices stocks")):
        d, v = ser(nm); ax.plot(d, v, color=c, lw=1.4, zorder=3); ax.text(d[-1] + 130 * day, v[-1], lab, color=c, fontsize=7.4, fontweight=500, va="center", ha="left", clip_on=False, linespacing=1.2)
    for e in (e16, e18): ax.axvline(e, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.text(e16 - 70 * day, 0.985, "2016: GICS creates\nReal Estate", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=6.8, color=INK, linespacing=1.25)
    ax.text(e18 + 70 * day, 0.985, "2018: GICS creates\nCommunication Services", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=6.8, color=INK, linespacing=1.25)
    ax.text(e16 - 70 * day, 0.655, ev("2016_real_estate", "RE_ies") + "\n63-day windows", ha="right", va="top", fontsize=6.6, color=cRE, linespacing=1.4)
    ax.text(pd.Timestamp("2020-10-15"), 0.555, ev("2018_comm_services", "CS_ies"), ha="left", va="top", fontsize=6.6, color=cCS, linespacing=1.4, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_ylim(0, 1.0); ax.set_yticks(np.arange(0, 1.01, 0.2)); years(ax); ax.set_ylabel("share of links inside the group"); ptitle(ax, "How cohesive each group was, before and after it became a sector")
    ax = fig.add_subplot(gs[1]); shade(ax, label=False); ax.axhline(0, color=FAINT, lw=0.6, zorder=1)
    for layer in ("pearson", "resid"):
        x = u[u.layer == layer].sort_values("quarter"); d = qdate(x.quarter); g = (x.ami_static_mean - x.ami_pit_mean).values; ax.plot(d, g, color=LAYER_COL[layer], lw=1.3, zorder=3)
        if layer == "pearson": ax.fill_between(d, 0, g, where=d < e16, color=LAYER_COL[layer], alpha=0.07, lw=0)
    for e in (e16, e18): ax.axvline(e, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.text(pd.Timestamp("2010-09-30"), 0.049, f"Today's labels fit the network better than\nthe labels then in force: {nhi} of {nq} quarters", ha="center", va="center", fontsize=7, color=INK, linespacing=1.35)
    ax.text(e18 + 120 * day, 0.004, "labels identical from here", ha="left", va="bottom", fontsize=6.6, color=MUTED)
    ax.text(d[-1] + 130 * day, 0.030, "Pearson", color=LAYER_COL["pearson"], fontsize=7.4, fontweight=500, va="center", clip_on=False)
    ax.text(d[-1] + 130 * day, 0.014, "Market mode\nremoved", color=LAYER_COL["resid"], fontsize=7.4, fontweight=500, va="center", clip_on=False, linespacing=1.2)
    ax.set_ylim(-0.012, 0.06); ax.set_yticks([0, 0.02, 0.04, 0.06]); years(ax); ax.set_ylabel("AMI gap"); ptitle(ax, "AMI with today's GICS labels minus AMI with the labels in force at the time")
    save(fig, "fig04_event_studies")

# ---------------------------------------------------------------- Figure 5a: what the network looks like
def fig5a():
    n = rd("snapshot_nodes"); e = rd("snapshot_edges"); w = rd("window_scalars"); w = w[w.horizon == H].set_index("quarter"); u = rd("unit_summary"); u = u[(u.horizon == H) & (u.layer == "pearson")].set_index("quarter")
    fig = plt.figure(figsize=(7.4, 5.1))
    top = head(fig, "What the network looks like: sector branches in a calm quarter, a fused core in the COVID quarter",
               "TMFG of Pearson correlations, 126-day window. One dot per stock, coloured by point-in-time GICS sector. A sector is named on the drawing where at least 60% of its stocks fall in one Leiden community.",
               "Reading: this is an illustration, not evidence. Positions come from a force-directed layout and have no units; only who is linked to whom is data. Figures 1 to 4 carry the measurements.", pad=0.50)
    axes = fig.subplots(1, 2, gridspec_kw=dict(left=0.012, right=0.988, top=top, bottom=0.86 / 5.1, wspace=0.04))
    for ax, (q, tag) in zip(axes, (("2017Q4", "calm quarter"), ("2020Q1", "COVID quarter"))):
        d = n[n.quarter == q].reset_index(drop=True); ed = e[(e.quarter == q) & (e.layer == "pearson")]; xy = d[["x_pearson", "y_pearson"]].to_numpy(float)
        xy = (xy - (xy.max(0) + xy.min(0)) / 2) / (xy.max(0) - xy.min(0)).max() + 0.5
        seg = np.stack([xy[ed.i.values], xy[ed.j.values]], axis=1); ax.add_collection(matplotlib.collections.LineCollection(seg, colors="#cfcdc7", linewidths=0.22, zorder=1))
        ax.scatter(xy[:, 0], xy[:, 1], s=5.5, c=[PAL.get(s, "#d5d4cf") for s in d.sector_pit], linewidths=0, zorder=2); labs = []
        for s, g in d.groupby("sector_pit"):
            cnt = g.comm_pearson.value_counts(); share = cnt.iloc[0] / len(g)
            if share < 0.6 or len(g) < 20: continue
            labs.append([np.median(xy[g.index[g.comm_pearson == cnt.index[0]]], axis=0), s, share])
        labs.sort(key=lambda t: t[0][0]); placed = []
        for c, s, share in labs:
            cand = [np.array([np.clip(c[0] + dx, 0.08, 0.92), np.clip(c[1] + dy, -0.06, 0.99)]) for dx, dy in ((0, 0.07), (0, -0.07), (0.13, 0), (-0.13, 0), (0.11, 0.06), (-0.11, 0.06), (0.11, -0.06), (-0.11, -0.06), (0, 0.12), (0, -0.12), (0.18, 0), (-0.18, 0), (0.16, 0.08), (-0.16, 0.08), (0.16, -0.08), (-0.16, -0.08))]
            crowd = lambda t: ((np.abs(xy[:, 0] - t[0]) < 0.105) & (np.abs(xy[:, 1] - t[1]) < 0.028)).sum() + 2 * np.hypot(*(t - c)) + 1000 * any(abs(t[0] - o[0]) < 0.16 and abs(t[1] - o[1]) < 0.04 for o in placed)
            t = min(cand, key=crowd); placed.append(t); ax.text(t[0], t[1], short(s), ha="center", va="center", fontsize=7, color=tcol(s), fontweight=600, zorder=5)
        named = ", ".join(f"{short(s)} {share:.0%}" for _, s, share in sorted(labs, key=lambda t: -t[2])) or "none"
        ax.text(0.0, 1.075, f"{q}, {tag}", transform=ax.transAxes, fontsize=8, fontweight=600, color=INK, va="bottom")
        ax.text(0.0, 1.025, f"{len(d)} stocks  ·  mean correlation {w.at[q, 'mean_rho_pearson']:.2f}  ·  AMI with sectors {u.at[q, 'ami_pit_mean']:.2f}", transform=ax.transAxes, fontsize=6.9, color=MUTED, va="bottom")
        ax.text(0.0, -0.035, f"Held together (60% or more of the sector in one community):\n{named}", transform=ax.transAxes, fontsize=6.7, color=INK, va="top", linespacing=1.4)
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_aspect("equal", anchor="N"); ax.axis("off")
    save(fig, "fig05a_network_snapshots")

# ---------------------------------------------------------------- Figure 5b: sector-by-community matrix
def _matrix(ax, d, layer, rows, first):
    df = d[["sector_pit", f"comm_{layer}"]].dropna(); df.columns = ["sector", "comm"]; ct = pd.crosstab(df.sector, df.comm).reindex([s for s in rows]).fillna(0)
    dom = ct.idxmax(); size = ct.sum(); cols = sorted(ct.columns, key=lambda c: (rows.index(dom[c]), -size[c])); ct = ct[cols]; total = ct.values.sum(); pure = 0
    for j, c in enumerate(cols):
        share = ct[c].max() / size[c]; pure += size[c] * (share >= 0.7); ax.plot([j, j], [-0.5, len(rows) - 0.5], color=GRID, lw=0.5, zorder=1)
        for i, s in enumerate(rows):
            v = ct.at[s, c]
            if v > 0: ax.scatter(j, i, s=v * 2.3, color=PAL[s], edgecolors="white", linewidths=0.4, zorder=3)
        if size[c] >= 12: ax.text(j, len(rows) - 0.05, f"{share * 100:.0f}", ha="center", va="top", fontsize=5.6, color=INK if share >= 0.7 else FAINT, fontweight=600 if share >= 0.7 else 400)
    ax.set_xlim(-0.8, len(cols) - 0.2); ax.set_ylim(len(rows) + 0.75, -0.8); ax.set_xticks([]); ax.grid(False); ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([short(s) for s in rows] if first else [], fontsize=6.6, color=INK)
    return pure / total, len(cols)

def fig5b():
    n = rd("snapshot_nodes"); u = rd("unit_summary"); u = u[u.horizon == H]; fig = plt.figure(figsize=(7.4, 6.6))
    top = head(fig, "When markets are calm, communities line up with sectors. In the COVID quarter the diagonal dissolves.",
               "Each circle is the number of stocks of one sector (row) that fall in one Leiden community (column). Columns are ordered by their largest sector. Under each column: the share of its largest sector, in per cent, dark when 70 or more. 126-day window, best of 20 runs.",
               "Reading: a clean diagonal means one sector, one community. Circles spread along a row are a sector split across communities. Circles stacked in a column are a community that mixes sectors. Single-sector: 70% or more of the community.", pad=0.46)
    gs = fig.add_gridspec(2, 2, left=0.135, right=0.885, top=top, bottom=0.62 / 6.6, hspace=0.30, wspace=0.05)
    for r, layer in enumerate(("pearson", "resid")):
        for c, (q, tag) in enumerate((("2017Q4", "calm quarter"), ("2020Q1", "COVID quarter"))):
            d = n[n.quarter == q]; rows = [s for s in SECTOR_ORDER if s in set(d.sector_pit)]; ax = fig.add_subplot(gs[r, c]); pure, k = _matrix(ax, d, layer, rows, c == 0)
            ami = u[u.layer == layer].set_index("quarter").at[q, "ami_pit_mean"]
            ax.text(0.0, 1.085, f"{LAYER_LAB[layer]}  ·  {q}, {tag}", transform=ax.transAxes, fontsize=7.8, fontweight=600, color=LAYER_COL[layer], va="bottom")
            ax.text(0.0, 1.025, f"{pure:.0%} of stocks in single-sector communities  ·  AMI {ami:.2f}", transform=ax.transAxes, fontsize=6.6, color=MUTED, va="bottom")
            if c == 0: left_rows = rows
            else:
                ax.yaxis.tick_right(); ax.set_yticklabels([short(s) if s != left_rows[i] else "" for i, s in enumerate(rows)], fontsize=6.6, color=INK)
            if r == 1: ax.set_xlabel(f"{k} communities, ordered by their largest sector", fontsize=6.6, labelpad=3)
            else: ax.text(0.5, -0.035, f"{k} communities", transform=ax.transAxes, fontsize=6.6, color=MUTED, ha="center", va="top")
    save(fig, "fig05b_sector_community_matrix")

# ---------------------------------------------------------------- Figure 6: prediction
def fig6():
    p = rd("predict_quarterly"); allq = p[(p.horizon == H) & (p.layer == "resid")]; x = allq.dropna(subset=["r2_oos_G"]); fig = plt.figure(figsize=(7.4, 4.1))
    c11, c10, c01 = (allq[k].mean() for k in ("y_g1_c1", "y_g1_c0", "y_g0_c1"))
    top = head(fig, "Communities add to what sector labels predict. Pairs that share both stay correlated.",
               "Prediction of the market-mode-removed correlation of every pair of stocks over the next quarter, using only information up to the current quarter. Coefficients are fitted one quarter earlier. 126-day window, 80 target quarters.",
               f"Reading: orange is what Leiden communities add to the model above it. A shared sector alone ({c10:.3f}) or a shared community alone ({c01:.3f}) says little; both together say much more ({c11:.3f}).", pad=0.70)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], left=0.175, right=0.985, top=top, bottom=0.80 / 4.1, wspace=0.36)
    ax = fig.add_subplot(gs[0]); rows = [("G", "Sector (GICS)", 5.2), ("GC", "+ communities", 4.4), ("L", "Past correlation", 2.8), ("GL", "+ sector", 2.0), ("GCL", "+ communities", 1.2)]
    m = {k: x[f"r2_oos_{k}"].mean() for k in ("G", "C", "GC", "L", "GL", "GCL")}; org = LAYER_COL["resid"]
    for k, lab, y in rows:
        comm = k in ("GC", "GCL"); base = m["G"] if k == "GC" else m["GL"] if k == "GCL" else 0; ax.barh(y, m[k], height=0.42, color="#e3e1db", zorder=2)
        if comm: ax.barh(y, m[k] - base, left=base, height=0.42, color=org, zorder=3)
        ax.text(m[k] + 0.004, y, f"{m[k]:.3f}", va="center", fontsize=7, color=INK)
        if comm: ax.text(m[k] + 0.031, y, f"+{m[k] - base:.3f}", va="center", fontsize=7, color=org, fontweight=600)
        ax.text(-0.006, y, lab, ha="right", va="center", fontsize=7.2, color=org if comm else INK, fontweight=500 if comm else 400)
    ax.set_yticks([]); ax.set_xlim(0, 0.215); ax.set_ylim(0.6, 5.8); ax.grid(False); ax.set_xticks([0, 0.05, 0.10, 0.15]); ax.spines["bottom"].set_visible(True); ax.set_xlabel("out-of-sample $R^2$ (mean over quarters)")
    fig.text(0.012, top + 0.40 / 4.1, "How well next-quarter co-movement is predicted", fontsize=7.8, fontweight=500, color=INK, va="bottom")
    ax = fig.add_subplot(gs[1]); cells = {(0, 0): "y_g1_c1", (1, 0): "y_g1_c0", (0, 1): "y_g0_c1", (1, 1): "y_g0_c0"}; vmax = allq["y_g1_c1"].mean()
    for (cx, cy), k in cells.items():
        v = allq[k].mean(); npairs = allq[k.replace("y_", "n_")].mean(); a = max(v, 0) / vmax
        ax.add_patch(Rectangle((cx + 0.025, 1 - cy + 0.025), 0.95, 0.95, fc=matplotlib.colors.to_rgba(org, 0.05 + 0.55 * a), ec="none"))
        ax.text(cx + 0.5, 1 - cy + 0.57, f"{v:.3f}".replace("-", "−"), ha="center", va="center", fontsize=12, fontweight=600, color=INK)
        ax.text(cx + 0.5, 1 - cy + 0.28, f"{npairs:,.0f} pairs", ha="center", va="center", fontsize=6.3, color=MUTED)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["same\ncommunity", "different\ncommunity"]); ax.set_yticks([1.5, 0.5]); ax.set_yticklabels(["same\nsector", "different\nsector"])
    ax.xaxis.tick_top(); ax.grid(False); ax.set_aspect("equal", anchor="N"); ax.tick_params(pad=3)
    fig.text(gs[1].get_position(fig).x0 - 0.07, top + 0.40 / 4.1, "Mean correlation next quarter, by status today", fontsize=7.8, fontweight=500, color=INK, va="bottom")
    save(fig, "fig06_predictive_baseline")

# ---------------------------------------------------------------- Figure 7: filters, mode ladder, noise edge
def fig7():
    u = rd("unit_summary"); u = u[u.horizon == H]; ex = rd("ext_summary"); rm = rd("rmt_spectrum")
    tm = u.pivot(index="quarter", columns="layer", values="ami_pit_mean"); pv = ex.pivot(index="quarter", columns="variant", values="ami_pit")
    ser = lambda k: tm[k] if k in tm.columns else pv[k]; ncm = ex.groupby("variant").n_comm.mean(); ncm["pearson"] = u[u.layer == "pearson"].mean_n_comm.mean()
    ks = list(range(2, 13)); lm = rm.groupby("horizon")[[f"lam{j}_over_edge" for j in ks]].mean(); l1 = (rm.lambda1 / rm.edge_adj).groupby(rm.horizon).mean()
    fig = plt.figure(figsize=(7.4, 4.35))
    top = head(fig, "TMFG keeps more sector structure than a tree, a threshold or no graph, and that structure lives in eigenmodes 2 to 10.",
               f"126-day windows, {len(tm)} quarters. Left and middle: agreement of Leiden communities with point-in-time GICS sectors (AMI), mean over quarters, bar = 10th to 90th percentile. "
               "Right: eigenvalues 2 to 12 of each window's correlation matrix as multiples of the random-matrix noise edge, mean over windows.",
               f"Reading: removing the market mode costs nothing ({ser('pca1').mean():.3f} against {ser('pearson').mean():.3f}); removing modes 2 onwards erodes the sector signal step by step, and a market-only simulation leaves none "
               f"({ser('sim1f').mean():.3f}). The 10th eigenvalue sits at {lm.at[63, 'lam10_over_edge']:.2f}, {lm.at[126, 'lam10_over_edge']:.2f} and {lm.at[252, 'lam10_over_edge']:.2f} times the noise edge at 63, 126 and 252 days: "
               "longer windows lift the sector modes out of the noise, while the market mode is far above it at every window.")
    bot = 1.05 / 4.35; ax1 = fig.add_axes([0.205, bot, 0.20, top - bot]); ax2 = fig.add_axes([0.475, bot, 0.235, top - bot]); ax3 = fig.add_axes([0.78, bot, 0.205, top - bot])
    rows = (("TMFG, planar (locked)", "pearson"), ("Minimum spanning tree", "mst"), ("Threshold, same edge count", "thr"), ("No graph: linkage tree", "hcK"))
    for i, (lab, k) in enumerate(rows):
        y = len(rows) - 1 - i; v = ser(k); c = LAYER_COL["pearson"] if k == "pearson" else INK
        ax1.plot([v.quantile(0.1), v.quantile(0.9)], [y, y], color=c, lw=1.1, alpha=0.35, solid_capstyle="round")
        ax1.plot(v.mean(), y, "o", ms=5, mfc=c if k == "pearson" else "white", mec=c, mew=1.2, zorder=3)
        ax1.text(v.quantile(0.9) + 0.015, y, f"{v.mean():.3f}", va="center", fontsize=6.8, color=c, fontweight=500)
        ax1.text(-0.03, y + 0.1, lab, transform=ax1.get_yaxis_transform(), ha="right", va="bottom", fontsize=7, color=INK)
        ax1.text(-0.03, y - 0.06, f"{ncm[k]:.0f} communities", transform=ax1.get_yaxis_transform(), ha="right", va="top", fontsize=6.2, color=MUTED)
    ax1.set_yticks([]); ax1.set_ylim(-0.6, len(rows) - 0.4); ax1.set_xlim(0, 0.56); ax1.grid(axis="y", visible=False); ax1.grid(axis="x", visible=True); ax1.set_xlabel("AMI with sectors"); ptitle(ax1, "Which filter")
    xs = [0, 1, 2, 3, 5, 10]; keys = ["pearson", "pca1", "pca2", "pca3", "pca5", "pca10"]; xp = np.arange(len(xs)); m = [ser(k).mean() for k in keys]
    ax2.fill_between(xp, [ser(k).quantile(0.1) for k in keys], [ser(k).quantile(0.9) for k in keys], color=LAYER_COL["pearson"], alpha=0.09, lw=0)
    ax2.plot(xp, m, color=LAYER_COL["pearson"], lw=1.4); ax2.plot(xp, m, "o", ms=3.8, mfc="white", mec=LAYER_COL["pearson"], mew=1.2, zorder=4)
    for x, v in zip(xp, m): ax2.text(x, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=6.4, color=LAYER_COL["pearson"], fontweight=500)
    rv = ser("resid").mean(); ax2.plot(1.0, rv, "o", ms=4.2, color=LAYER_COL["resid"], zorder=5)
    ax2.annotate(f"equal-weight market\nresidual (locked) {rv:.3f}", (1.0, rv), xytext=(1.55, 0.50), fontsize=6.3, color=LAYER_COL["resid"], ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=LAYER_COL["resid"], lw=0.6, shrinkA=1, shrinkB=3))
    sv = ser("sim1f").mean(); ax2.axhline(sv, color=MUTED, lw=0.9, ls=(0, (4, 3))); ax2.text(len(xs) - 1, sv + 0.012, f"market-only simulation {sv:.3f}", ha="right", va="bottom", fontsize=6.3, color=MUTED)
    ax2.set_xticks(xp); ax2.set_xticklabels(["none"] + [str(k) for k in xs[1:]]); ax2.set_xlim(-0.3, len(xs) - 0.7); ax2.set_ylim(-0.03, 0.58); ax2.set_xlabel("largest principal modes removed")
    ptitle(ax2, "Which modes carry the sectors")
    ax3.set_yscale("log"); ax3.axhspan(0.4, 1, color=BAND, lw=0, zorder=0); ax3.axhline(1, color=MUTED, lw=0.8)
    ax3.text(0.8, 0.95, "noise edge", ha="left", va="top", fontsize=6.3, color=MUTED)
    for h, c in ((63, FAINT), (126, LAYER_COL["pearson"]), (252, INK)):
        v = lm.loc[h].to_numpy(); ax3.plot(ks, v, color=c, lw=1.3); ax3.plot(ks, v, "o", ms=2.6, color=c)
        ax3.text(12.2, {252: 7.4, 126: 6.0, 63: 4.85}[h], f"{h}-day window", ha="right", va="center", fontsize=6.6, color=c if c != FAINT else MUTED, fontweight=500)
    ax3.set_xlim(0.6, 12.4); ax3.set_ylim(0.6, 10); ax3.set_yticks([1, 2, 4, 8]); ax3.set_yticklabels(["1×", "2×", "4×", "8×"]); ax3.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax3.tick_params(which="minor", length=0)
    ax3.text(12.2, 3.3, f"market mode (rank 1):\n{l1.min():.0f}–{l1.max():.0f}× the edge", ha="right", va="center", fontsize=6.1, color=MUTED, linespacing=1.2)
    ax3.set_xticks([2, 4, 6, 8, 10, 12]); ax3.set_xlabel("eigenvalue rank"); ptitle(ax3, "Why longer windows help")
    save(fig, "fig07_filters_and_modes")

# ---------------------------------------------------------------- Figure 8: sub-industries and stocks that sit with another sector
SUBSHORT = {"Oil & Gas Refining & Marketing": "Refining & marketing", "Oil & Gas Equipment & Services": "Oilfield services", "Oil & Gas Exploration & Production": "Exploration & production",
            "Oil & Gas Storage & Transportation": "Storage & pipelines", "Oil & Gas Drilling": "Drilling", "Multi-Family Residential REITs": "Apartment REITs", "Electronic Equipment & Instruments": "Electronic equipment",
            "Technology Hardware, Storage & Peripherals": "Tech hardware", "Construction Machinery & Heavy Transportation Equipment": "Construction machinery", "Industrial Machinery & Supplies & Components": "Industrial machinery",
            "Paper & Plastic Packaging Products & Materials": "Packaging", "Consumer Staples Merchandise Retail": "Staples merchandise retail", "Semiconductor Materials & Equipment": "Semiconductor equipment",
            "Transaction & Payment Processing Services": "Payment processing", "Human Resource & Employment Services": "HR & employment services", "Apparel, Accessories & Luxury Goods": "Apparel & luxury",
            "Soft Drinks & Non-alcoholic Beverages": "Soft drinks", "Interactive Media & Services": "Interactive media", "Interactive Home Entertainment": "Video games", "Hotels, Resorts & Cruise Lines": "Hotels & cruise lines",
            "Fertilizers & Agricultural Chemicals": "Fertilizers", "Environmental & Facilities Services": "Environmental services", "Integrated Telecommunication Services": "Integrated telecom",
            "Asset Management & Custody Banks": "Asset managers & custody", "Investment Banking & Brokerage": "Investment banking", "Electrical Components & Equipment": "Electrical equipment",
            "Life Sciences Tools & Services": "Life-science tools", "Health Care Equipment": "Health care equipment", "Research & Consulting Services": "Research & consulting", "Financial Exchanges & Data": "Exchanges & data",
            "Data Center REITs": "Data center REITs", "Wireless Telecommunication Services": "Wireless telecom", "Cable & Satellite": "Cable & satellite", "Movies & Entertainment": "Movies & entertainment",
            "Distillers & Vintners": "Distillers", "Agricultural Products & Services": "Agricultural products", "Commodity Chemicals": "Commodity chemicals", "Diversified Support Services": "Support services",
            "Trading Companies & Distributors": "Trading & distributors", "Industrial Conglomerates": "Conglomerates", "Electric Utilities": "Electric utilities", "Multi-Utilities": "Multi-utilities"}
def subshort(s):
    if s in SUBSHORT: return SUBSHORT[s]
    w = str(s).split(); return " ".join([w[0]] + [x if (x.isupper() or "REIT" in x) else x.lower() for x in w[1:]])
def coname(c):
    c = str(c).split(";")[0].split(" (")[0].split(" to 20")[0].strip(); c = c.title() if c.isupper() else c
    for suf in (" Corporation", " Corp", " Inc", " Co", " Holdings", " Technologies", " Innovations"): c = c[: -len(suf)] if c.endswith(suf) else c
    return c.replace("P P G Industries", "PPG Industries").replace("Amazon Com", "Amazon").replace("Scripps E W", "E.W. Scripps")

def fig8():
    sc = rd("subindustry_cohesion"); co = rd("sector_cohesion"); ms = rd("stock_misfits"); last = sc.sort_values("quarter").groupby("sub_industry").sector.last()
    g = sc[sc.layer == "pearson"].groupby("sub_industry").agg(quarters=("quarter", "nunique"), n=("n", "mean"), top=("top_share", "mean")); g = g[g.quarters >= 40].copy(); g["sector"] = g.index.map(last)
    par = co[(co.horizon == H) & (co.layer == "pearson") & (co.scheme == "static")].groupby("sector").top_share.mean(); secs = sorted(g.sector.unique(), key=lambda s: -g[g.sector == s].top.max())
    st = ms[(ms.layer == "pearson") & (ms.quarters >= 40)].sort_values("host_share", ascending=False).head(12); k90 = int((g.top >= 0.9).sum())
    fig = plt.figure(figsize=(7.4, 6.6))
    top = head(fig, f"Sector cohesion is carried by a few sub-industries that move as one block: {k90} of {len(g)} keep 90% or more of their stocks in one community.",
               f"126-day Pearson TMFG, best of 20 Leiden seeds, mean over quarters. Left: one dot per GICS sub-industry with 4+ stocks in 40+ quarters (area = stocks), tick = the whole sector. "
               "Right: stocks whose community is led by the same other sector in the most quarters.",
               "Reading: small groups fit in one community more easily, so compare dots of similar size; the sector tick is a reference, not a test. Discount retailers sit with Consumer Discretionary, "
               "Amazon, Tesla and Netflix with technology, building-products makers with consumer cyclicals.", pad=0.3)
    bot = 0.98 / 6.6; ax = fig.add_axes([0.165, bot, 0.40, top - bot]); ax2 = fig.add_axes([0.82, bot, 0.14, top - bot])
    for i, s in enumerate(secs):
        y = -i; d = g[g.sector == s].sort_values("top"); ax.axhline(y, color=GRID, lw=0.6, zorder=0)
        ax.plot([par[s]] * 2, [y - 0.3, y + 0.3], color=tcol(s), lw=1.6, solid_capstyle="butt", zorder=2)
        ax.scatter(d.top, [y] * len(d), s=6 + d.n * 2.6, color=PAL[s], edgecolors="white", linewidths=0.6, zorder=3)
        lab = [(d.iloc[-1], 0.2, "bottom")] + ([(d.iloc[0], -0.2, "top")] if len(d) > 1 else [])
        for r, dy, va in lab: ax.text(r.top, y + dy, subshort(r.name), ha="center" if 0.35 < r.top < 0.93 else ("right" if r.top >= 0.93 else "left"), va=va, fontsize=5.8, color=tcol(s))
    ax.set_yticks([-i for i in range(len(secs))]); ax.set_yticklabels([short(s) for s in secs]); [t.set_color(tcol(s)) for t, s in zip(ax.get_yticklabels(), secs)]
    ax.set_ylim(-len(secs) + 0.45, 0.6); ax.set_xlim(0.2, 1.04); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True); ax.set_xlabel("share of the group's stocks in its largest community")
    ptitle(ax, "Sub-industries (dots) and their sector (tick)", pad=8)
    for i, r in enumerate(st.itertuples()):
        y = -i; c = tcol(r.host_sector); ax2.plot([0, r.host_share], [y, y], color=PAL.get(r.host_sector, FAINT), lw=2.2, solid_capstyle="butt"); ax2.text(r.host_share + 0.04, y, f"{r.host_share:.0%}", va="center", fontsize=6.3, color=c)
        ax2.text(-0.04, y + 0.08, f"{coname(r.company)}", ha="right", va="bottom", fontsize=6.9, color=INK)
        ax2.text(-0.04, y - 0.04, f"{short(r.sector)} → {short(r.host_sector)}", ha="right", va="top", fontsize=5.9, color=MUTED)
    ax2.set_xlim(0, 1); ax2.set_ylim(-len(st) + 0.45, 0.6); ax2.set_yticks([]); ax2.set_xticks([0, 0.5, 1]); ax2.set_xticklabels(["0", "50", "100%"]); ax2.grid(axis="y", visible=False); ax2.grid(axis="x", visible=True)
    ax2.set_xlabel("share of quarters"); fig.text(0.62, top + 0.3 / 6.6 - 0.17 / 6.6, "Stocks that live with another sector", fontsize=7.8, fontweight=500, color=INK, va="bottom")
    save(fig, "fig08_subindustries")

# ---------------------------------------------------------------- Figure 9: market-revealed industry tree
def fig9():
    from . import tree as TR
    Z, labs, sec = TR.tree("pearson"); nb = TR.neighbours("pearson").set_index("sub_industry"); n = len(labs)
    from scipy.cluster.hierarchy import leaves_list
    order = list(leaves_list(Z)); ypos = {leaf: i for i, leaf in enumerate(order)}; xy = {i: (0.0, float(ypos[i])) for i in range(n)}; members = {i: {i} for i in range(n)}
    k = int(nb.same_sector.sum()); rnd = nb.random_same_sector.mean(); mutual = []
    for a, r in nb[~nb.same_sector].iterrows():
        if nb.at[r.nearest, "nearest"] == a and (r.nearest, a) not in mutual: mutual.append((a, r.nearest))
    fig = plt.figure(figsize=(7.4, 9.4))
    top = head(fig, f"The market's own industry tree: {k} of {n} sub-industries sit closest to a sub-industry of their own sector, against {rnd:.0%} if neighbours were random.",
               "Average-linkage tree on 1 − P(A, B), where P(A, B) is the probability that a stock of A and a stock of B share a Leiden community (126-day Pearson TMFG, 20 seeds, all quarters; sub-industries with 3+ stocks "
               f"in {TR.MIN_QUARTERS}+ quarters). A branch takes the sector's colour when every sub-industry below it belongs to that sector, grey when sectors mix.",
               "Reading: ◆ marks sub-industries whose closest neighbour is in another sector. Mutual cross-sector pairs: " + "; ".join(f"{subshort(a)} – {subshort(b)}" for a, b in mutual) + ".", pad=0.15)
    bot = 0.98 / 9.4; ax = fig.add_axes([0.04, bot, 0.56, top - bot])
    def col(mem):
        ss = {sec.iloc[i] for i in mem}; return tcol(ss.pop()) if len(ss) == 1 else FAINT
    for j, (a, b, hgt, _) in enumerate(Z):
        a, b = int(a), int(b); xa, ya = xy[a]; xb, yb = xy[b]; m = members[a] | members[b]; members[n + j] = m; xy[n + j] = (hgt, (ya + yb) / 2)
        for (xc, yc), cm in (((xa, ya), members[a]), ((xb, yb), members[b])): ax.plot([xc, hgt], [yc, yc], color=col(cm), lw=1.0 if col(cm) != FAINT else 0.8, solid_capstyle="butt")
        ax.plot([hgt, hgt], [ya, yb], color=col(m), lw=1.0 if col(m) != FAINT else 0.8, solid_capstyle="butt")
    for i in range(n):
        y = ypos[i]; s = sec.iloc[i]; ax.plot(-0.012, y, "s", ms=3.2, color=PAL[s], clip_on=False)
        ax.text(-0.03, y, subshort(labs[i]) + ("  ◆" if not nb.at[labs[i], "same_sector"] else ""), ha="left", va="center", fontsize=6.0, color=tcol(s), clip_on=False, transform=ax.transData)
    ax.set_xlim(Z[:, 2].max() * 1.02, -0.012); ax.set_ylim(-0.8, n - 0.2); ax.set_yticks([]); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("1 − co-membership (left = joined only by the market as a whole)"); ax.spines["bottom"].set_visible(False)
    leg = [s for s in SECTOR_ORDER if s in set(sec)]
    for i, s in enumerate(leg): fig.text(0.79, top - 0.02 - i * 0.017, "■", color=PAL[s], fontsize=8, va="top"); fig.text(0.81, top - 0.02 - i * 0.017, s, color=tcol(s), fontsize=6.8, va="top")
    save(fig, "fig09_industry_tree")

# ---------------------------------------------------------------- Figure 10: the card metrics as distributions over quarters
def fig10():
    D = rd("check_sector_series"); S = rd("check_sector_distributions").set_index(["metric", "sector"]); crisis = set(C.CRISIS_QUARTERS)
    order = S.loc["cohesion"].sort_values("median", ascending=False, kind="stable").index.tolist(); n = len(order)
    panels = [("cohesion", "Cohesion", "share of the sector's links\nthat stay inside it", (0, 1)),
              ("market_dependence", "Market dependence", "market-residual minus\nPearson cohesion", None),
              ("communities", "Granularity", "communities the sector\nis spread over", None),
              ("top_share", "Largest community", "share of the sector in\nits largest community", (0, 1))]
    fig = plt.figure(figsize=(7.4, 5.1))
    top = head(fig, "A sector's signature is a distribution, not a point: Consumer Staples and Health Care swing widely and their means sit below their medians, while Financials and Industrials barely move",
               "Every 126-day quarter, point-in-time GICS labels, Pearson TMFG unless stated. Box: 25th to 75th percentile of quarters. Whisker: 5th to 95th. Line: median. Diamond: mean. Orange: NBER recession quarters. Grey: quarters beyond the whiskers. Sectors ordered by median cohesion.",
               "Reading: the stability column of the card is the width of the cohesion box, and the crisis column is where the orange dots sit against the box. Real Estate and Communication Services have two recession quarters each (2020), Telecom six (2008 to 2009).", pad=0.30)
    gs = fig.add_gridspec(1, len(panels), left=0.175, right=0.975, top=top, bottom=1.02 / 5.1, wspace=0.14)
    rng = np.random.default_rng(0)
    for j, (m, title, xlab, lim) in enumerate(panels):
        ax = fig.add_subplot(gs[j]); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
        for i, sec in enumerate(order):
            y = n - 1 - i; r = S.loc[(m, sec)]; d = D[(D.metric == m) & (D.sector == sec)]; c = PAL[sec]; dc = tcol(sec)
            ax.plot([r.p05, r.p95], [y, y], color=dc, lw=0.8, solid_capstyle="butt", zorder=2)
            ax.add_patch(Rectangle((r.p25, y - 0.28), r.p75 - r.p25, 0.56, facecolor=c, edgecolor=dc, lw=0.6, alpha=0.85, zorder=3))
            ax.plot([r["median"]] * 2, [y - 0.28, y + 0.28], color=INK, lw=1.2, solid_capstyle="butt", zorder=4)
            ax.plot(r["mean"], y, "D", ms=3.0, mfc="white", mec=INK, mew=0.7, zorder=5)
            out = d[((d.value < r.p05) | (d.value > r.p95)) & ~d.quarter.isin(crisis)]
            ax.scatter(out.value, y + rng.uniform(-0.12, 0.12, len(out)), s=4, color=FAINT, lw=0, zorder=2)
            cr = d[d.quarter.isin(crisis)]
            ax.scatter(cr.value, y + 0.42 + rng.uniform(-0.05, 0.05, len(cr)), s=7, color=LAYER_COL["resid"], edgecolors="white", linewidths=0.3, zorder=6)
        if m == "market_dependence": ax.axvline(0, color=FAINT, lw=0.7, ls=(0, (3, 2)), zorder=1)
        if lim: ax.set_xlim(*lim)
        ax.set_ylim(-0.7, n - 0.2); ax.set_yticks(range(n)); ax.spines["bottom"].set_visible(True)
        ax.set_yticklabels([f"{short(s)} ({int(S.loc[('cohesion', s)].quarters)} q)" for s in order[::-1]] if j == 0 else [])
        if j == 0:
            for t, s in zip(ax.get_yticklabels(), order[::-1]): t.set_color(tcol(s)); t.set_fontsize(6.6)
        ax.set_xlabel(xlab, fontsize=6.5, linespacing=1.2); ptitle(ax, title)
    save(fig, "fig10_sector_distributions")

FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": lambda: (fig5a(), fig5b()), "6": fig6, "7": fig7, "8": fig8, "9": fig9, "10": fig10}
if __name__ == "__main__":
    style()
    for k in (sys.argv[1:] or list(FIGS)): FIGS[k]()
