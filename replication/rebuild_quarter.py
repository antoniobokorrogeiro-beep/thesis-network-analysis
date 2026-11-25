"""Rebuild one quarter of the thesis from the return panel and compare it with the stored network.

Usage (repository root):  python replication/rebuild_quarter.py 2017Q4 [horizon=126]

Needs data/processed/v2/returns_by_node.pkl and node_metadata.csv, which pipeline_v2/universe.py builds from the vendor
export (not redistributable; see replication/README.md). The script
  1. cuts the complete-case window ending at the quarter end (no imputation),
  2. builds the Pearson and market-residual correlation matrices, the TMFG and 20 Leiden runs, with the same code as
     pipeline_v2/networks.py,
  3. compares nodes, edges and partitions with data/processed/v2/networks/<h>/<quarter>.npz,
  4. recomputes the quarter's AMI with the labels in force and each sector's internal edge share (IES)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments/fixes_2026-11-24"))
from pipeline_v2 import universe as U, config as C
from pipeline_v2.networks import window, market_residuals, tmfg_arrays, leiden_runs
from common import pit_labels_2023, ami

q = sys.argv[1]; h = int(sys.argv[2]) if len(sys.argv) > 2 else 126
R, meta = U.load(); pos = {qq: p for hh, qq, p in U.units(R.index) if hh == h}[q]
w = window(R, pos, h); nodes = list(w.columns); X = w.to_numpy(float); N = len(nodes)
print(f"{q}, {h}-day window {w.index[0].date()} to {w.index[-1].date()}: {N} stocks with a return on every day")
z = np.load(C.NET / str(h) / f"{q}.npz"); same_nodes = list(z["nodes"]) == nodes
print(f"  nodes identical to stored network: {same_nodes}")
lab = pit_labels_2023(meta, q).reindex(nodes).to_numpy(object)
for layer, corr in (("pearson", np.corrcoef(X.T)), ("resid", np.corrcoef(market_residuals(X).T))):
    e, wt, _ = tmfg_arrays(corr, nodes, False); parts, qual = leiden_runs(N, e, wt)
    es = {tuple(sorted(x)) for x in e.tolist()}; so = {tuple(sorted(x)) for x in z[f"{layer}_edges"].tolist()}
    same_parts = np.mean([ami(a, b) for a, b in zip(parts, z[f"{layer}_parts"])])
    ok = np.array([isinstance(x, str) for x in lab]); a_new = np.mean([ami(lab[ok], p[ok]) for p in parts]); a_old = np.mean([ami(lab[ok], p[ok]) for p in z[f"{layer}_parts"]])
    print(f"  {layer:8s} edges {len(es)} (3N-6 = {3 * N - 6}), identical to stored: {es == so}; mean AMI rebuilt vs stored partitions {same_parts:.4f}")
    print(f"           AMI with labels in force: rebuilt {a_new:.4f}, stored {a_old:.4f}")
    if layer == "pearson":
        deg = np.bincount(e.ravel(), minlength=N).astype(float); a, b = lab[e[:, 0]], lab[e[:, 1]]
        rows = [(s, int((lab == s).sum()), 2 * ((a == s) & (b == s)).sum() / deg[lab == s].sum()) for s in sorted({x for x in lab if isinstance(x, str)})]
        print(pd.DataFrame(rows, columns=["sector", "stocks", "IES"]).round(3).to_string(index=False))
