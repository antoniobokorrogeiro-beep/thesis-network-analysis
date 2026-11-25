"""Copy of checks_2026-11-23/fig_lit_schematics.py with the March 2023 GICS revision on the timeline (25 Nov).
Chapter 2 schematics (24 Nov): fig02_spectral_layers and fig03_regime_timeline, in the style of pipeline_v2.figures."""
import sys, numpy as np, pandas as pd, matplotlib
sys.path.insert(0, sys.argv[1]); from pipeline_v2 import figures as F
from matplotlib.patches import FancyBboxPatch, Rectangle
F.style(); plt = F.plt; OUT = sys.argv[2]
INK, MUTED, FAINT, BAND, GRID = F.INK, F.MUTED, F.FAINT, F.BAND, F.GRID
COL = F.LAYER_COL

def box(ax, x, y, w, h, fc=BAND, ec="none", lw=0.0, r=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=1))

def arrow(ax, x0, y0, x1, y1, c=MUTED, lw=0.9, rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, mutation_scale=7,
                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"), zorder=2)

# ---------------------------------------------------------------- spectral layers
def spectral():
    fig = plt.figure(figsize=(7.4, 4.45))
    top = F.head(fig, "Three definitions of dependence isolate different parts of the return spectrum",
                 "Each layer is built from the same daily returns, keeps a different part of the eigenvalue spectrum, and feeds the same downstream pipeline.",
                 None, pad=0.10)
    ax = fig.add_axes([0.01, 0.02, 0.98, top - 0.02]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    # input
    box(ax, 0.0, 0.50, 0.15, 0.40)
    ax.text(0.075, 0.79, "Daily returns", ha="center", va="center", fontsize=7.6, fontweight=600, color=INK)
    ax.text(0.075, 0.70, "$N$ stocks $\\times$ $T$ days", ha="center", va="center", fontsize=7, color=MUTED)
    for k in range(6):
        yy = 0.60 - k * 0.0
    xs = np.linspace(0.02, 0.13, 40); rng = np.random.default_rng(3)
    for k, yy in enumerate((0.625, 0.585, 0.545)):
        ax.plot(xs, yy + 0.012 * np.cumsum(rng.normal(0, 0.35, len(xs))) / 4, color=FAINT, lw=0.7)
    # branches
    rows = [("pearson", "Pearson correlation", "$\\rho_{ij}=\\mathrm{corr}(r_i,r_j)$", (1, 1, 1), "keeps the market mode, sector modes and noise"),
            ("resid", "Market-residual correlation", "$r_{i,t}=\\alpha_i+\\beta_i m_t+\\varepsilon_{i,t}$, $\\ \\mathrm{corr}(\\varepsilon_i,\\varepsilon_j)$",
             (0, 1, 1), "subtracts the equal-weight market factor; sector modes remain"),
            ("partial", "Ledoit–Wolf partial correlation", "$-\\Theta_{ij}/\\sqrt{\\Theta_{ii}\\Theta_{jj}},\\ \\ \\Theta=\\hat\\Sigma_{\\mathrm{LW}}^{-1}$",
             (0, 0, 1), "conditions on the other $N-2$ stocks; shared sector factors are absorbed")]
    ys = [0.86, 0.70, 0.54]; bx, bw = 0.215, 0.52; sx = 0.765
    for (key, name, formula, keep, note), y in zip(rows, ys):
        c = COL[key]
        arrow(ax, 0.152, 0.70, bx - 0.008, y, c=c, lw=0.9, rad=0.0)
        box(ax, bx, y - 0.065, bw, 0.13, fc="white", ec=GRID, lw=0.6)
        ax.add_patch(Rectangle((bx, y - 0.065), 0.006, 0.13, fc=c, ec="none", zorder=2))
        ax.text(bx + 0.02, y + 0.03, name, ha="left", va="center", fontsize=7.6, fontweight=600, color=c)
        ax.text(bx + 0.02, y - 0.005, formula, ha="left", va="center", fontsize=6.8, color=INK)
        ax.text(bx + 0.02, y - 0.042, note, ha="left", va="center", fontsize=6.4, color=MUTED)
        # spectrum strip: market | sectors 2-10 | noise
        segs = [("$\\lambda_1$", 0.035), ("modes 2–10", 0.105), ("noise", 0.08)]; x = sx
        for (lab, w), on in zip(segs, keep):
            if lab.startswith("$"):
                fc = matplotlib.colors.to_rgba(INK, 0.80) if on else "white"
            elif lab == "modes 2–10":
                fc = matplotlib.colors.to_rgba(c, 0.85) if on else "white"
            else:
                fc = matplotlib.colors.to_rgba(FAINT, 0.45) if on else "white"
            ax.add_patch(Rectangle((x, y - 0.03), w - 0.004, 0.06, fc=fc, ec=GRID if not on else "none", lw=0.6, zorder=2))
            if not on: ax.plot([x + 0.004, x + w - 0.008], [y - 0.024, y + 0.024], color=FAINT, lw=0.7, zorder=3)
            ax.text(x + (w - 0.004) / 2, y, lab, ha="center", va="center", fontsize=6.2,
                    color=("white" if on and not lab == "noise" else MUTED), zorder=4)
            x += w
        if key == "partial":
            ax.text(sx + 0.22 / 2, y - 0.06, "direct residual links only", ha="center", va="top", fontsize=6.2, color=c, style="italic")
    ax.text(sx + 0.11, 0.955, "Part of the spectrum retained", ha="center", va="center", fontsize=6.8, color=MUTED)
    # converge to pipeline
    py = 0.20; steps = [("Mantegna distance", "$d_{ij}=\\sqrt{2(1-\\rho_{ij})}$"), ("TMFG", "$3N-6$ edges, planar"),
                        ("Leiden communities", "20 runs per network"), ("Signature card", "cohesion · market effect\ngranularity · composition")]
    xs = [0.04, 0.29, 0.54, 0.77]; ws = [0.21, 0.21, 0.19, 0.22]
    # merge: one connector from the branch stack down to the start of the pipeline
    xm = bx + bw * 0.5; yb = 0.41
    ax.plot([xm, xm], [ys[-1] - 0.067, yb], color=MUTED, lw=0.9, zorder=1)
    ax.plot([xs[0] + ws[0] * 0.5, xm], [yb, yb], color=MUTED, lw=0.9, zorder=1)
    arrow(ax, xs[0] + ws[0] * 0.5, yb, xs[0] + ws[0] * 0.5, py + 0.09, c=MUTED, lw=0.9)
    for a, b in ((ys[0], ys[1]), (ys[1], ys[2])):
        ax.plot([xm, xm], [a - 0.065, b + 0.065], color=MUTED, lw=0.9, zorder=0)
    ax.text(xm + 0.012, 0.432, "each layer, every quarter, three windows", ha="left", va="center", fontsize=6.6, color=MUTED, style="italic")
    for i, ((t, s), x, w) in enumerate(zip(steps, xs, ws)):
        last = i == len(steps) - 1
        box(ax, x, py - 0.08, w, 0.165, fc=matplotlib.colors.to_rgba(COL["resid"], 0.10) if last else BAND)
        ax.text(x + w / 2, py + 0.035, t, ha="center", va="center", fontsize=7.4, fontweight=600, color=INK)
        ax.text(x + w / 2, py - 0.03, s, ha="center", va="center", fontsize=6.4, color=MUTED, linespacing=1.3)
        if i < len(steps) - 1: arrow(ax, x + w + 0.006, py, xs[i + 1] - 0.006, py)
    fig.savefig(OUT + "/fig02_spectral_layers.pdf"); fig.savefig(OUT + "/fig02_spectral_layers.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- regime timeline
def timeline():
    q = lambda s: pd.Period(s, "Q"); qs = lambda s: q(s).start_time; qe = lambda s: q(s).end_time
    fig = plt.figure(figsize=(7.4, 3.25))
    top = F.head(fig, "Macroeconomic stress windows and GICS structural revisions across the 2004–2024 sample",
                 "NBER recession quarters (shaded), the two sector-level GICS changes (dashed) and the eight-quarter windows of the event studies.",
                 None, pad=0.32)
    ax = fig.add_axes([0.03, 0.12, 0.94, top - 0.12])
    x0, x1 = pd.Timestamp("2004-01-01"), pd.Timestamp("2024-12-31")
    ax.set_xlim(x0, x1); ax.set_ylim(0, 1); ax.set_yticks([]); ax.grid(False)
    for sp in ("left", "right", "top"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_visible(True); ax.spines["bottom"].set_color(FAINT)
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2)); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(matplotlib.dates.YearLocator(1)); ax.tick_params(axis="x", which="both", length=3, color=FAINT)
    # recessions
    for a, b, name in (("2008Q1", "2009Q2", "Global Financial Crisis\n2008Q1–2009Q2 (6 quarters)"), ("2020Q1", "2020Q2", "COVID-19 shock\n2020Q1–2020Q2 (2 quarters)")):
        ax.axvspan(qs(a), qe(b), color="#e6e4df", lw=0, zorder=0)
        mid = qs(a) + (qe(b) - qs(a)) / 2
        ax.text(qe(b) + pd.Timedelta(days=60), 0.965, name, ha="left", va="top", fontsize=6.6, color=MUTED, linespacing=1.3)
    # GICS changes
    cRE, cCS = F.tcol("Real Estate"), F.PAL["Communication Services"]
    for d, c, txt, ha, dx in ((qs("2016Q3"), cRE, "2016Q3: Real Estate moved out of\nFinancials into its own sector (60)", "right", -40),
                              (qs("2018Q4"), cCS, "2018Q4: Telecommunication Services broadened\ninto Communication Services, absorbing media\nand internet firms from Cons. Discretionary and IT", "left", 40)):
        ax.axvline(d, color=c, lw=1.0, ls=(0, (3, 2)), zorder=3)
        ax.text(d + pd.Timedelta(days=dx), 0.74, txt, ha=ha, va="top", fontsize=6.5, color=c, linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=4)
    c23 = F.tcol("Financials"); d23 = qs("2023Q1") + pd.Timedelta(days=75)
    ax.axvline(d23, color=c23, lw=1.0, ls=(0, (3, 2)), zorder=3)
    ax.text(d23 - pd.Timedelta(days=40), 0.50, "2023Q1: payment and transaction firms\nmoved from IT to Financials, general\nmerchandise stores to Cons. Staples", ha="right", va="top",
            fontsize=6.5, color=c23, linespacing=1.3, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=4)
    # event windows
    def bracket(a, b, y, c, lab, filled):
        xa, xb = qs(a), qe(b)
        ax.plot([xa, xa, xb, xb], [y - 0.025, y, y, y - 0.025], color=c, lw=1.1, solid_capstyle="butt", zorder=3)
        ax.add_patch(Rectangle((matplotlib.dates.date2num(xa), y - 0.025), matplotlib.dates.date2num(xb) - matplotlib.dates.date2num(xa), 0.025,
                               fc=matplotlib.colors.to_rgba(c, 0.18 if filled else 0.06), ec="none", zorder=2))
        ax.text(xa + (xb - xa) / 2, y + 0.02, lab, ha="center", va="bottom", fontsize=6.2, color=c,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"), zorder=5)
    bracket("2014Q3", "2016Q2", 0.30, cRE, "before", False); bracket("2016Q3", "2018Q2", 0.30, cRE, "after", True)
    bracket("2016Q4", "2018Q3", 0.10, cCS, "before", False); bracket("2018Q4", "2020Q3", 0.10, cCS, "after", True)
    ax.text(qs("2014Q3") - pd.Timedelta(days=60), 0.29, "2016 event study, 8 + 8 quarters\n2014Q3–2016Q2 vs 2016Q3–2018Q2", ha="right", va="center", fontsize=6.4, color=cRE, linespacing=1.3)
    ax.text(qs("2014Q3") - pd.Timedelta(days=60), 0.09, "2018 event study, 8 + 8 quarters\n2016Q4–2018Q3 vs 2018Q4–2020Q3", ha="right", va="center", fontsize=6.4, color=cCS, linespacing=1.3)
    fig.savefig(OUT + "/fig03_regime_timeline.pdf"); fig.savefig(OUT + "/fig03_regime_timeline.png", dpi=150); plt.close(fig)

spectral(); timeline()
