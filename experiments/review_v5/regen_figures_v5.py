"""v5 figures: same data and code as experiments/fixes_2026-11-24/regen_figures_2023.py, with
(1) one term per concept in the images ("edges", "Market-residual"), and
(2) the "modes 2-10 only" label of Figure 4.2 moved off the curve.
Writes outputs/v2/figures_v5; existing figure folders are not touched and no table is rewritten.
Usage (repo root): python experiments/review_v5/regen_figures_v5.py 2 3 4 5b 7 10"""
import sys, runpy
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/fixes_2026-11-24"))
G = runpy.run_path(str(ROOT / "experiments/fixes_2026-11-24/regen_figures_2023.py"), run_name="regen_v5")
F, C, plt = G["F"], G["C"], G["plt"]
C.FIG = ROOT / "outputs/v2/figures_v5"
F.LAYER_LAB["resid"] = "Market-residual"
REPL = [("share of links", "share of edges"), ("sector's links", "sector's edges"), ("links inside", "edges inside"),
        ("Market mode removed", "Market-residual"), ("Market mode\nremoved", "Market-residual")]
def fix(s):
    if not isinstance(s, str): return s
    for a, b in REPL: s = s.replace(a, b)
    return s
def wrap(cls, name, pos):
    orig = getattr(cls, name)
    def f(self, *a, **k):
        a = list(a)
        if len(a) > pos: a[pos] = fix(a[pos])
        if "label" in k: k["label"] = fix(k["label"])
        if "s" in k: k["s"] = fix(k["s"])
        if "text" in k: k["text"] = fix(k["text"])
        return orig(self, *a, **k)
    setattr(cls, name, f)
wrap(plt.Axes, "text", 2); wrap(plt.Axes, "set_xlabel", 0); wrap(plt.Axes, "set_ylabel", 0); wrap(plt.Axes, "set_title", 0)
wrap(plt.Axes, "plot", 99); wrap(plt.Axes, "fill_between", 99); wrap(plt.Axes, "scatter", 99); wrap(plt.Figure, "text", 2); wrap(plt.Figure, "suptitle", 0)
_ann = plt.Axes.annotate
def ann(self, s, xy, *a, **k):
    s = fix(s)
    if str(s).startswith("modes 2–10 only"):             # Figure 4.2 centre: label below the curve, clear of the value labels
        k["xytext"] = (0.15, 0.14); k["ha"] = "left"
    return _ann(self, s, xy, *a, **k)
plt.Axes.annotate = ann
names = sys.argv[1:] or ["2", "3", "4", "5b", "7", "10"]
F.style()
for n in names:
    (G[f"fig{n}"] if f"fig{n}" in G and n in ("3", "7", "8") else getattr(F, f"fig{n}"))()
