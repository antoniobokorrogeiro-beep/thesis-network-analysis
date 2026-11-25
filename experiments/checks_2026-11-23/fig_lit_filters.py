"""Figure 2.1 (24 Nov): the same ten stocks filtered three ways (threshold, MST, TMFG), 126 days to 2017-12-29."""
import sys, itertools, numpy as np, pandas as pd, networkx as nx, matplotlib
sys.path.insert(0, sys.argv[1]); from pipeline_v2 import figures as F, universe as U
F.style(); plt = F.plt
R, meta = U.load()
pick = [("1537_0", "JPM", "Financials"), ("1752_0", "C", "Financials"), ("5403_0", "WFC", "Financials"),
        ("2405_0", "DUK", "Utilities"), ("6874_0", "SO", "Utilities"), ("357_0", "AEP", "Utilities"),
        ("1_0", "AAPL", "Information Technology"), ("8611_0", "MSFT", "Information Technology"),
        ("2735_0", "XOM", "Energy"), ("1553_0", "CVX", "Energy")]
end = R.index.searchsorted(pd.Timestamp("2017-12-29"), side="right"); W = R.iloc[end - 126:end][[p[0] for p in pick]]
rho = W.corr().to_numpy(); n = len(pick); s = 1 - np.sqrt(2 * (1 - rho)) / 2
pairs = sorted(((s[i, j], i, j) for i, j in itertools.combinations(range(n), 2)), reverse=True)
thr = nx.Graph(); thr.add_nodes_from(range(n)); thr.add_edges_from((i, j) for _, i, j in pairs[:3 * n - 6])
full = nx.Graph(); full.add_weighted_edges_from((i, j, 1 - w) for w, i, j in pairs); mst = nx.minimum_spanning_tree(full)
# TMFG: tetrahedron of the 4 stocks with the largest summed similarity, then greedy insertion into faces
start = list(np.argsort(-s.sum(1))[:4]); tm = nx.Graph(); tm.add_nodes_from(range(n)); tm.add_edges_from(itertools.combinations(start, 2))
faces = [tuple(f) for f in itertools.combinations(start, 3)]; out = [v for v in range(n) if v not in start]
while out:
    g, v, f = max((s[v, f[0]] + s[v, f[1]] + s[v, f[2]], v, f) for v in out for f in faces)
    tm.add_edges_from((v, u) for u in f); faces.remove(f); faces += [(v, f[0], f[1]), (v, f[0], f[2]), (v, f[1], f[2])]; out.remove(v)
ang = {"Financials": 90, "Utilities": 210, "Information Technology": 330, "Energy": 270}
pos = {}
for sec, a in ang.items():
    idx = [k for k, p in enumerate(pick) if p[2] == sec]
    for m, k in enumerate(idx):
        t = np.deg2rad(a + (m - (len(idx) - 1) / 2) * 26); pos[k] = (np.cos(t), np.sin(t))
fig = plt.figure(figsize=(7.4, 3.3))
top = F.head(fig, "A threshold, a tree and a TMFG keep different links from the same correlations",
             "Ten S&P 500 stocks from four sectors, 126 trading days to 29 December 2017. Each panel keeps links by a different rule; node colour is the GICS sector.",
             "Reading: the tree links every stock but only as branches, so three stocks can never all be linked to each other. At this small size the threshold and the TMFG keep similar links; across 650 stocks the threshold leaves about half of them with no link at all (Section 4.3), while the TMFG links every stock and keeps triangles.", pad=0.30)
axs = [fig.add_axes([0.02 + i * 0.33, 0.75 / 3.3, 0.30, top - 0.75 / 3.3]) for i in range(3)]
for ax, (G, title) in zip(axs, ((thr, f"Threshold: strongest {3*n-6} pairs"), (mst, f"Minimum spanning tree: {n-1} links"), (tm, f"TMFG: {3*n-6} links"))):
    for i, j in G.edges(): ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color=F.FAINT, lw=0.8, zorder=1)
    for k, (_, tk, sec) in enumerate(pick):
        ax.scatter(*pos[k], s=150, color=F.PAL[sec], edgecolors="white", linewidths=0.8, zorder=3)
        ax.text(pos[k][0] * 1.24, pos[k][1] * 1.24, tk, ha="center", va="center", fontsize=6.4, color=F.INK)
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_aspect("equal"); ax.axis("off"); F.ptitle(ax, title, pad=2)
    iso = [pick[k][1] for k in G.nodes() if G.degree(k) == 0]
    tri = sum(nx.triangles(G).values()) // 3
    ax.text(0, -1.55, f"{G.number_of_edges()} links, {tri} triangles" + (f", isolated: {', '.join(iso)}" if iso else ""), ha="center", va="top", fontsize=6.3, color=F.MUTED)
fig.savefig(sys.argv[2] + ".pdf"); fig.savefig(sys.argv[2] + ".png", dpi=150)
print("isolated thr", [pick[k][1] for k in thr.nodes() if thr.degree(k) == 0], "tm edges", tm.number_of_edges(), "planar", nx.check_planarity(tm)[0])
