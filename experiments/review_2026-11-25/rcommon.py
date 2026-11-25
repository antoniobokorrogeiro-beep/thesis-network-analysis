"""Shared helpers for the 25 Nov 2026 review analyses. Reuses experiments/fixes_2026-11-24/common.py (2023-aware labels,
corrected sub-industries, AMI, BH, Newey-West). Nothing in pipeline_v2 or the locked tables is changed."""
import sys, zlib, itertools
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fixes_2026-11-24"))
from common import *          # noqa: F401,F403  (np, pd, U, C, load_unit, pit_labels_2023, bh, nw_t, ami, group_mixing ...)
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
NETS = HERE / "networks"
CR = set(C.CRISIS_QUARTERS)

def card_feats(e, best, deg, nc, c, K):
    """IES, largest-community share and communities spanned for every sector code in c (-1 = unlabelled)."""
    a, b = c[e[:, 0]], c[e[:, 1]]; same = (a == b) & (a >= 0)
    ein = np.bincount(a[same], minlength=K); vol = np.bincount(c[c >= 0], weights=deg[c >= 0], minlength=K)
    ies = 2 * ein / np.where(vol > 0, vol, np.nan)
    ct = np.bincount(c[c >= 0] * nc + best[c >= 0], minlength=K * nc).reshape(K, nc); ns = ct.sum(1)
    return ies, ct.max(1) / np.maximum(ns, 1), (ct > 0).sum(1)

def placements(qs, has08=True, has20=True):
    """All placements of one 6-quarter and one 2-quarter non-overlapping block (the block placebo of Chapter 3)."""
    T = len(qs); out = []
    for s6, s2 in itertools.product(range(T - 5) if has08 else [None], range(T - 1) if has20 else [None]):
        m = np.zeros(T, bool)
        if s6 is not None: m[s6:s6 + 6] = True
        if s2 is not None:
            if m[s2:s2 + 2].any(): continue
            m[s2:s2 + 2] = True
        out.append(m)
    return np.array(out)

def spearman(x, y):
    x = pd.Series(x).rank().to_numpy(); y = pd.Series(y).rank().to_numpy(); return float(np.corrcoef(x, y)[0, 1])
