"""Robustness experiment: does the industry signal survive market-mode removal,
a survivorship-correct universe, and alternative filters?  (126d window by default)"""
import sys, time, numpy as np, pandas as pd, networkx as nx, igraph as ig, leidenalg
from sklearn.covariance import LedoitWolf
from sklearn.metrics import adjusted_mutual_info_score as AMI
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
ROOT, UNIVERSE, WIN, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
K0, K1 = int(sys.argv[5]), int(sys.argv[6])
sys.path.insert(0, ROOT)
from temporal_sp500_tmfg import build_tmfg_from_correlation, correlation_to_similarity, correlation_to_distance
rng = np.random.default_rng(7)
if UNIVERSE == 'pipe':
    M = pd.read_pickle('pipe_matrix.pkl'); sec = pd.read_csv('pipe_meta.csv').set_index('ticker')['sector']
else:
    M = pd.read_pickle('ent_matrix.pkl'); sec = pd.read_csv('ent_meta.csv').set_index('entity_id')['sector']
M.columns = M.columns.astype(str); sec.index = sec.index.astype(str); sec = sec.dropna()
idx = M.index
qe = pd.Series(idx).groupby(pd.Series(idx).dt.to_period('Q')).max()

def leiden(g):
    nodes = list(g.nodes()); pos = {n: i for i, n in enumerate(nodes)}
    G = ig.Graph(n=len(nodes), edges=[(pos[u], pos[v]) for u, v in g.edges()])
    w = [float(g[u][v]['similarity']) for u, v in g.edges()]
    p = leidenalg.find_partition(G, leidenalg.ModularityVertexPartition, weights=w, seed=42)
    lab = np.empty(len(nodes), dtype=int)
    for c, mem in enumerate(p):
        lab[list(mem)] = c
    return pd.Series(lab, index=nodes), p.quality()

def score(g, tag, q, extra=None):
    lab, mod = leiden(g)
    common = [n for n in lab.index if n in sec.index]
    s = sec.reindex(common)
    ami = AMI(s.values, lab.reindex(common).values)
    e = [(u, v) for u, v in g.edges() if u in sec.index and v in sec.index]
    same = np.mean([sec[u] == sec[v] for u, v in e]) if e else np.nan
    cnt = s.value_counts(); n = cnt.sum(); exp = float((cnt * (cnt - 1)).sum() / (n * (n - 1)))
    row = dict(universe=UNIVERSE, window=WIN, quarter=q, variant=tag, n_nodes=g.number_of_nodes(), n_edges=g.number_of_edges(),
               ami=ami, n_comm=int(lab.nunique()), modularity=mod, within_sector=same, within_expected=exp,
               transitivity=nx.transitivity(g))
    if extra: row.update(extra)
    return row

def graph_from_edges(nodes, pairs, sim):
    g = nx.Graph(); g.add_nodes_from(nodes)
    for i, j in pairs:
        g.add_edge(nodes[i], nodes[j], similarity=float(sim[i, j]))
    return g

rows = []
t0 = time.time()
for k, (q, d) in enumerate(qe.items()):
    if not (K0 <= k < K1): continue
    pos = idx.searchsorted(d, side='right')
    if pos - WIN < 0: continue
    w = M.iloc[pos - WIN:pos]
    if UNIVERSE == 'ent':
        w = w.loc[:, w.notna().mean() >= 0.95].fillna(0.0)
    w = w.loc[:, w.var() > 1e-12]
    nodes = list(w.columns); N = len(nodes); X = w.to_numpy(float)
    q = str(q)
    # V1 Pearson
    C = w.corr()
    mean_rho = (C.values.sum() - N) / (N * (N - 1))
    ev = np.linalg.eigvalsh(C.values); lam1_share = ev[-1] / N
    g = build_tmfg_from_correlation(C.copy()); rows.append(score(g, 'pearson_tmfg', q, dict(mean_rho=mean_rho, lam1_share=lam1_share)))
    S = correlation_to_similarity(C.copy()).to_numpy()
    # MST
    cost = 2.0 - S; np.fill_diagonal(cost, 0.0); t = minimum_spanning_tree(cost).tocoo()
    rows.append(score(graph_from_edges(nodes, zip(t.row, t.col), S), 'pearson_mst', q))
    # threshold with the TMFG edge budget (3N-6)
    iu = np.triu_indices(N, 1); order = np.argsort(S[iu])[::-1][:3 * N - 6]
    rows.append(score(graph_from_edges(nodes, zip(iu[0][order], iu[1][order]), S), 'pearson_threshold_3n6', q))
    # no graph: average-linkage clustering cut at 11
    D = correlation_to_distance(C.copy()).to_numpy(); np.fill_diagonal(D, 0.0)
    hc = fcluster(linkage(squareform(D, checks=False), 'average'), 11, 'maxclust')
    lab = pd.Series(hc, index=nodes); common = [n for n in nodes if n in sec.index]
    rows.append(dict(universe=UNIVERSE, window=WIN, quarter=q, variant='pearson_hclust11', n_nodes=N, ami=AMI(sec.reindex(common).values, lab.reindex(common).values), n_comm=11))
    # V2 market-model residuals (equal-weight market)
    m = X.mean(axis=1); mc = m - m.mean(); Xc = X - X.mean(axis=0)
    beta = Xc.T @ mc / (mc @ mc); R = Xc - np.outer(mc, beta)
    Cr = pd.DataFrame(np.corrcoef(R.T), index=nodes, columns=nodes)
    g = build_tmfg_from_correlation(Cr.copy()); rows.append(score(g, 'mktresid_tmfg', q, dict(mean_rho=(Cr.values.sum() - N) / (N * (N - 1)))))
    Dr = correlation_to_distance(Cr.copy()).to_numpy(); np.fill_diagonal(Dr, 0.0)
    hc = fcluster(linkage(squareform(Dr, checks=False), 'average'), 11, 'maxclust'); lab = pd.Series(hc, index=nodes)
    rows.append(dict(universe=UNIVERSE, window=WIN, quarter=q, variant='mktresid_hclust11', n_nodes=N, ami=AMI(sec.reindex(common).values, lab.reindex(common).values), n_comm=11))
    # V4 Ledoit-Wolf partial, |.| (thesis specification)
    lw = LedoitWolf().fit(X); P = np.linalg.inv(lw.covariance_); dd = np.sqrt(np.outer(np.diag(P), np.diag(P)))
    pc = -P / dd; np.fill_diagonal(pc, 1.0); pc = np.clip(pc, -1, 1)
    signed = pd.DataFrame(pc, index=nodes, columns=nodes); dep = signed.abs()
    g = build_tmfg_from_correlation(signed.copy(), distance=correlation_to_distance(dep.copy()), similarity=dep.copy())
    off = np.abs(pc[iu])
    rows.append(score(g, 'lwpartial_abs_tmfg', q, dict(lw_shrinkage=lw.shrinkage_, mean_rho=float(off.mean()))))
    # V5 null: each series independently permuted in time (destroys all cross-sectional dependence)
    Xs = np.column_stack([rng.permutation(X[:, j]) for j in range(N)])
    Cs = pd.DataFrame(np.corrcoef(Xs.T), index=nodes, columns=nodes)
    g = build_tmfg_from_correlation(Cs.copy()); rows.append(score(g, 'shuffled_null_tmfg', q))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(q, N, round(time.time() - t0), flush=True)
print('DONE', flush=True)
