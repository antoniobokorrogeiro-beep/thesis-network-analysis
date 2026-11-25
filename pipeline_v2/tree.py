"""Market-revealed industry tree from sub-industry co-membership (`subind_comembership.csv`, written by pipeline_v2.industries).

co-membership P(A, B): probability that a stock of sub-industry A and a stock of B sit in the same Leiden community, averaged over the
                      20 seeds and over the 126-day quarters in which both have 3+ stocks. P(A, A) uses pairs of distinct stocks of A.
neighbours:           each sub-industry's closest other sub-industry (largest P(A, B)), whether it is in the same GICS sector, and the
                      share expected if the neighbour were drawn at random from the other sub-industries.
tree:                 average-linkage dendrogram on 1 - P(A, B).
Sub-industries enter when they have 3+ stocks in at least MIN_QUARTERS quarters.  Pure pandas/scipy; used by lock_results and figures."""
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from . import config as C

MIN_QUARTERS = 40


def comembership(layer="pearson", min_quarters=MIN_QUARTERS):
    s = pd.read_csv(C.TAB / "subind_comembership.csv"); s = s[s.layer == layer]
    d = s[s.a == s.b].set_index("a"); keep = list(d.index[d.quarters >= min_quarters]); sec = d.sector_a.reindex(keep)
    M = pd.DataFrame(0.0, index=keep, columns=keep)
    for r in s[s.a.isin(keep) & s.b.isin(keep)].itertuples(): M.at[r.a, r.b] = r.comembership; M.at[r.b, r.a] = r.comembership
    return M, sec


def neighbours(layer="pearson"):
    M, sec = comembership(layer); b = M.to_numpy().copy(); within = np.diag(b).copy(); np.fill_diagonal(b, -1)
    nn = [M.index[i] for i in b.argmax(1)]; n = len(M); per = sec.value_counts()
    d = pd.DataFrame(dict(sub_industry=M.index, sector=sec.values, nearest=nn, nearest_sector=sec.reindex(nn).values, comembership=b.max(1), within=within))
    d["same_sector"] = d.sector == d.nearest_sector; d["random_same_sector"] = (d.sector.map(per) - 1) / (n - 1)
    return d


def tree(layer="pearson"):
    M, sec = comembership(layer); D = 1 - M.to_numpy().copy(); np.fill_diagonal(D, 0); D = (D + D.T) / 2
    return linkage(squareform(D, checks=False), "average"), list(M.index), sec
