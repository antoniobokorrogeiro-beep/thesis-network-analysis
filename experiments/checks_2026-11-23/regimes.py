"""Checks B and C (23 Nov).
B: sector-pair mixing on point-in-time labels (126-day, Pearson and resid), calm vs NBER recession quarters.
C: block placebo for every recession comparison: the observed recession-minus-calm difference is ranked among all
placements of a 6-quarter and a 2-quarter block (the shape of 2008Q1-2009Q2 and 2020Q1-Q2) in the quarters where
the series exists. p = share of placements with |difference| >= observed. Also Newey-West t for the market effect."""
import sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from pipeline_v2 import config as C, universe as U
from pipeline_v2.metrics import group_mixing
R, meta = U.load(); Q = [q for h, q, p in U.units(R.index) if h == 126]; CR = set(C.CRISIS_QUARTERS)
rows = []
for q in Q:
    z = np.load(C.NET / "126" / f"{q}.npz"); nodes = z["nodes"]; n = len(nodes)
    lab = U.pit_labels(meta, q).reindex(nodes).where(lambda s: s.notna(), None).to_numpy(object)
    for layer in ("pearson", "resid"):
        e = z[f"{layer}_edges"]; deg = np.bincount(e.ravel(), minlength=n).astype(float)
        for s, r, obs, exp, lift in group_mixing(e, deg, lab): rows.append(dict(quarter=q, layer=layer, a=s, b=r, edges=obs, expected=exp, lift=lift))
mix = pd.DataFrame(rows); mix.to_csv(sys.argv[2] + "/pair_mixing_pit_126.csv", index=False)

def block_placebo(series):
    """series: pd.Series indexed by quarter (only quarters where it exists). Returns obs diff, n placements, p."""
    qs = list(series.index); x = series.to_numpy(float); crisis = np.array([q in CR for q in qs])
    if crisis.sum() == 0 or (~crisis).sum() == 0: return np.nan, 0, np.nan
    obs = x[crisis].mean() - x[~crisis].mean()
    # blocks: one of length 6 if the 2008-09 block is in range, one of length 2 if 2020 is
    has08 = any(q in CR and q.startswith("200") for q in qs); has20 = any(q in CR and q.startswith("2020") for q in qs)
    T = len(qs); diffs = []
    starts6 = range(T - 5) if has08 else [None]; starts2 = range(T - 1) if has20 else [None]
    for s6, s2 in itertools.product(starts6, starts2):
        m = np.zeros(T, bool)
        if s6 is not None: m[s6:s6 + 6] = True
        if s2 is not None:
            if m[s2:s2 + 2].any(): continue
            m[s2:s2 + 2] = True
        diffs.append(x[m].mean() - x[~m].mean())
    diffs = np.array(diffs); return obs, len(diffs), (np.abs(diffs) >= abs(obs) - 1e-12).mean()

def nw_t(x, lags=4):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; T = len(x); u = x - x.mean(); g0 = u @ u / T; s = g0
    for l in range(1, lags + 1): s += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / T
    return x.mean() / np.sqrt(s / T)

out = []
card = pd.read_csv(sys.argv[3])  # card_null.csv
for s, g in card.groupby("sector"):
    g = g.set_index("quarter").reindex([q for q in Q if q in set(g.quarter)])
    for col in ("pearson_ies", "resid_ies", "pearson_top_share", "market_effect"):
        obs, npl, p = block_placebo(g[col]); out.append(dict(kind="sector", series=col, a=s, b="", quarters=len(g),
            recession_quarters=sum(q in CR for q in g.index), calm=g[col][[q not in CR for q in g.index]].mean(),
            recession=g[col][[q in CR for q in g.index]].mean(), diff=obs, placements=npl, p_block=p))
    me = g["market_effect"]; out.append(dict(kind="market_effect_nw", series="market_effect", a=s, b="", quarters=len(g), diff=me.mean(),
        t_nw4=nw_t(me), share_positive=(me > 0).mean(), t_nonoverlap=nw_t(me.iloc[::-2].to_numpy(), lags=0)))
for layer in ("pearson", "resid"):
    m = mix[mix.layer == layer]
    for (a, b), g in m.groupby(["a", "b"]):
        g = g.set_index("quarter")["lift"].reindex([q for q in Q if q in set(g.quarter)])
        obs, npl, p = block_placebo(g); out.append(dict(kind=f"pair_{layer}", series="lift", a=a, b=b, quarters=len(g),
            recession_quarters=sum(q in CR for q in g.index), calm=g[[q not in CR for q in g.index]].mean(),
            recession=g[[q in CR for q in g.index]].mean(), diff=obs, placements=npl, p_block=p))
    # within vs between summary, pit labels
    w = m[m.a == m.b].groupby("quarter").lift.mean(); bt = m[m.a != m.b].groupby("quarter").lift.mean()
    for nm, ser in (("within", w), ("between", bt)):
        ser = ser.reindex(Q); obs, npl, p = block_placebo(ser)
        out.append(dict(kind=f"mix_summary_{layer}", series=nm, a="", b="", quarters=len(ser), recession_quarters=8,
            calm=ser[[q not in CR for q in Q]].mean(), recession=ser[[q in CR for q in Q]].mean(), diff=obs, placements=npl, p_block=p))
pd.DataFrame(out).to_csv(sys.argv[2] + "/regime_checks.csv", index=False)
