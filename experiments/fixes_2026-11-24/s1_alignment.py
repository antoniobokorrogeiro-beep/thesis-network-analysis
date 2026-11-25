"""Fix A1: AMI and same-sector edge share with the 2023 revision added to the point-in-time labels (all horizons, all layers)."""
from common import *
import sys
R, meta = U.load(); rows = []
part = int(sys.argv[1]) if len(sys.argv) > 1 else 0; nparts = int(sys.argv[2]) if len(sys.argv) > 2 else 1
units = [u for i, u in enumerate(U.units(R.index)) if i % nparts == part]
for h, q, pos in units:
    z = load_unit(h, q); nodes = z["nodes"]
    for scheme, lab in (("pit", U.pit_labels(meta, q)), ("pit2023", pit_labels_2023(meta, q))):
        l = lab.reindex(nodes).to_numpy(object); ok = np.array([isinstance(x, str) for x in l]); cnt = pd.Series(l[ok]).value_counts(); nn = cnt.sum()
        for layer in C.LAYERS:
            e = z[f"{layer}_edges"]; parts = z[f"{layer}_parts"]; a, b = l[e[:, 0]], l[e[:, 1]]; both = ok[e[:, 0]] & ok[e[:, 1]]
            v = [ami(l[ok], p[ok]) for p in parts]
            rows.append(dict(horizon=h, quarter=q, layer=layer, scheme=scheme, ami=np.mean(v), ami_sd=np.std(v, ddof=1), within=float((a[both] == b[both]).mean()), within_expected=float((cnt * (cnt - 1)).sum() / (nn * (nn - 1)))))
pd.DataFrame(rows).to_csv(OUT / f"alignment_2023_part{part}.csv", index=False); print("done", part, len(rows))
