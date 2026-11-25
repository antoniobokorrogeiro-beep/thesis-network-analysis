"""Exploratory probes on the stored 126-day networks (NOT part of the locked results).
C: are communities finer than sectors (homogeneity / completeness; AMI against sub-industry)?
D: are communities just market-beta groups?   E: do communities persist from one quarter to the next?"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from sklearn.metrics import adjusted_mutual_info_score as AMI, homogeneity_completeness_v_measure as HCV
from pipeline_v2 import config as C, universe as U
from pipeline_v2.metrics import load_unit
from pipeline_v2.networks import window
R, meta = U.load(); mk = meta[meta.kept].set_index("node"); rows = []; prev = {}
for h, q, pos in U.units(R.index):
    if h != 126: continue
    z = load_unit(h, q); nodes = list(z["nodes"]); lab = U.pit_labels(meta, q).reindex(nodes).to_numpy(object); sub = mk.sub_industry.reindex(nodes); ok = sub.notna().to_numpy()
    X = window(R, pos, h).to_numpy(float); m = X.mean(1); mc = m - m.mean(); b = (X - X.mean(0)).T @ mc / (mc @ mc); bq = pd.qcut(pd.Series(b).rank(method="first"), 11, labels=False).to_numpy()
    for layer in ("pearson", "resid", "partial", "null"):
        parts = z[f"{layer}_parts"]; best = parts[int(np.argmax(z[f"{layer}_q"]))]; hc = np.array([HCV(lab, p)[:2] for p in parts[:5]])
        r = dict(quarter=q, layer=layer, homogeneity=hc[:, 0].mean(), completeness=hc[:, 1].mean(), ami_sector=np.mean([AMI(lab, p) for p in parts[:5]]),
                 ami_subind=np.mean([AMI(sub[ok], p[ok]) for p in parts[:5]]), n_subind=int(sub[ok].nunique()), ami_beta11=np.mean([AMI(bq, p) for p in parts[:5]]), ami_sector_beta11=AMI(lab, bq))
        if layer in prev:
            pn, pb = prev[layer]; common = [n for n in nodes if n in pn]; ia = [nodes.index(n) for n in common]; ib = [pn[n] for n in common]; r["persistence"] = AMI(pb[ib], best[ia]); r["n_common"] = len(common)
        prev[layer] = ({n: i for i, n in enumerate(nodes)}, best); rows.append(r)
d = pd.DataFrame(rows); d.to_csv(Path(__file__).with_name("probe_126.csv"), index=False)
print(d.groupby("layer")[["homogeneity", "completeness", "ami_sector", "ami_subind", "n_subind", "ami_beta11", "ami_sector_beta11", "persistence"]].mean().round(3).to_string())
