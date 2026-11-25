import os
"""Shared helpers for the 24 Nov 2026 fixes. numpy/pandas only (the device VM has no scipy/sklearn/igraph).
Adds the March 2023 GICS revision to the point-in-time labels, without touching pipeline_v2."""
import sys, math, itertools
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline_v2 import config as C, universe as U
OUT = Path(__file__).resolve().parent / "out"; OUT.mkdir(exist_ok=True)
FIRST_2023 = "2023Q1"   # changes effective after the close on 17 March 2023, so the 2023Q1 quarter-end already carries the new labels
IT, CD = "Information Technology", "Consumer Discretionary"
DPOS = "Data Processing & Outsourced Services"
# node -> (sector before 2023Q1, sub-industry before 2023, note)
MOVERS_2023 = {
    "33276_1": (IT, DPOS, "Visa; S&P list of 14"), "31200_0": (IT, DPOS, "Mastercard; S&P list of 14"), "14355_0": (IT, DPOS, "PayPal; S&P list of 14"),
    "30510_0": (IT, DPOS, "FIS; S&P list of 14"), "9028_0": (IT, DPOS, "Fiserv; S&P list of 14"), "30402_0": (IT, DPOS, "Global Payments; S&P list of 14"),
    "8367_0": (IT, DPOS, "Jack Henry; S&P list of 14"), "33945_0": (IT, DPOS, "Fleetcor/Corpay; S&P list of 14"),
    "708_0": (IT, DPOS, "ADP; S&P list of 14"), "5720_0": (IT, DPOS, "Paychex; S&P list of 14"), "32728_1": (IT, DPOS, "Broadridge; S&P list of 14"),
    "2186_0": (CD, "General Merchandise Stores", "Target; S&P list of 14"), "2351_0": (CD, "General Merchandise Stores", "Dollar General; S&P list of 14"),
    "2351_1": (CD, "General Merchandise Stores", "Dollar General; S&P list of 14"), "18129_0": (CD, "General Merchandise Stores", "Dollar Tree; S&P list of 14"),
    "12720_0": (IT, "Application Software", "Paycom; IT Application Software at S&P 500 entry (Jan 2020), Industrials now; switch date assumed 2023Q1"),
    "32344_0": (IT, DPOS, "Western Union; Data Processing & Outsourced Services discontinued in 2023, not an index member then"),
    "30501_0": (IT, DPOS, "Alliance Data / Bread Financial; switch date uncertain, assumed 2023Q1"),
}
def pit_labels_2023(nodes_meta, quarter):
    lab = U.pit_labels(nodes_meta, quarter)
    if quarter < FIRST_2023:
        for nd, (old, _, _) in MOVERS_2023.items():
            if nd in lab.index: lab[nd] = old
    return lab
SUB_FIX = pd.read_csv(Path(__file__).resolve().parent / "subindustry_corrections.csv").set_index("node").sub_industry
USE_SUB_FIX = os.environ.get("SUB_FIX", "1") == "1"
def meta_fixed(meta):
    m = meta.copy(); f = m.node.map(SUB_FIX); m["sub_industry"] = f.where(f.notna(), m.sub_industry); return m
def meta_with_old_subs(meta):
    m = meta.copy()
    if USE_SUB_FIX:
        f = m.node.map(SUB_FIX); m["sub_industry"] = f.where(f.notna(), m.sub_industry)
    for nd, (_, sub, _) in MOVERS_2023.items(): m.loc[m.node == nd, "sub_industry"] = sub
    return m
def load_unit(h, q):
    z = np.load(C.NET / str(h) / f"{q}.npz", allow_pickle=False); return {k: z[k] for k in z.files}
_LF = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 5001)))])
def _ent(c):
    p = c[c > 0] / c.sum(); return -(p * np.log(p)).sum()
def ami(a, b):
    """Adjusted mutual information, arithmetic mean normalisation (same as sklearn default)."""
    a = pd.factorize(np.asarray(a))[0]; b = pd.factorize(np.asarray(b))[0]; N = len(a)
    if len(np.unique(a)) == len(np.unique(b)) == 1: return 1.0
    ka, kb = a.max() + 1, b.max() + 1; ct = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float)
    ai, bj = ct.sum(1), ct.sum(0); nz = ct > 0
    mi = (ct[nz] / N * (np.log(ct[nz] * N) - np.log(np.outer(ai, bj)[nz]))).sum()
    emi = 0.0; lf = _LF
    for x in ai.astype(int):
        for y in bj.astype(int):
            lo, hi = max(1, x + y - N), min(x, y)
            if lo > hi: continue
            nij = np.arange(lo, hi + 1)
            lg = lf[x] + lf[y] + lf[N - x] + lf[N - y] - lf[N] - lf[nij] - lf[x - nij] - lf[y - nij] - lf[N - x - y + nij]
            emi += (nij / N * (np.log(N * nij) - math.log(x * y)) * np.exp(lg)).sum()
    ha, hb = _ent(ai), _ent(bj); den = (ha + hb) / 2 - emi
    if abs(den) < 1e-15: return 0.0
    return (mi - emi) / den
def group_mixing(e, deg, groups):
    m2 = deg.sum(); a, b = groups[e[:, 0]], groups[e[:, 1]]; labs = sorted({g for g in groups if g is not None}); rows = []
    vol = {g: deg[groups == g].sum() for g in labs}
    for i, s in enumerate(labs):
        for r in labs[i:]:
            obs = int(((a == s) & (b == r)).sum() + (((a == r) & (b == s)).sum() if r != s else 0))
            exp = vol[s] * vol[r] / m2 if r != s else vol[s] ** 2 / (2 * m2)
            rows.append((s, r, obs, exp, obs / exp if exp > 0 else np.nan))
    return rows
def nw_t(x, lags=4):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; T = len(x); u = x - x.mean(); s = u @ u / T
    for l in range(1, lags + 1): s += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / T
    return x.mean() / np.sqrt(s / T)
def bh(p):
    p = np.asarray(p, float); n = np.isfinite(p).sum(); o = np.argsort(np.where(np.isfinite(p), p, np.inf)); out = np.full(len(p), np.nan); prev = 1.0
    for rank in range(n, 0, -1):
        i = o[rank - 1]; prev = min(prev, p[i] * n / rank); out[i] = prev
    return out
