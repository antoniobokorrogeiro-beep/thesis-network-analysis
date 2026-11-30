"""Stage 0: entity-keyed return matrix, segment split, static and point-in-time sector labels."""
import numpy as np, pandas as pd
from . import config as C

def build():
    C.V2.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(C.RAW, parse_dates=["date"])
    M = r.pivot(index="date", columns="entity_id", values="return_daily").sort_index()   # raises on duplicates
    idx = M.index; pos = pd.Series(np.arange(len(idx)), index=idx)
    meta = r.sort_values("date").groupby("entity_id").agg(name=("entity_name", "last"), vendor_sector=("gics_sector", "last"),
                                                          tickers=("ticker", lambda s: "/".join(pd.unique(s))))
    ref = pd.read_csv(C.GICS_REF).set_index("Ticker")
    def sub_of(tk):
        for t in tk.split("/"):
            if t in ref.index and isinstance(ref.at[t, "GICS Sub-Industry"], str):
                return ref.at[t, "GICS Sub-Industry"]
        return None
    ov = pd.read_csv(C.OVERRIDES).set_index(["entity_id", "segment"])
    cols, rows = {}, []
    for e in M.columns:
        s = M[e]; p = pos[s.dropna().index].values
        cuts = np.where(np.diff(p) > C.GAP_DAYS)[0]
        starts = np.r_[p[0], p[cuts + 1]]; ends = np.r_[p[cuts], p[-1]]
        nseg = len(starts)
        for k, (a, b) in enumerate(zip(starts, ends)):
            o = ov.loc[(e, k)] if (e, k) in ov.index else None
            action = o["action"] if o is not None else ""
            if action == "drop":
                rows.append(dict(node=f"{e}_{k}", entity_id=e, segment=k, kept=False, reason=o["note"], start=idx[a], end=idx[b])); continue
            final = k == nseg - 1
            sector = meta.at[e, "vendor_sector"]; source = "vendor"
            if action == "relabel": sector, source = o["sector"], "manual"
            elif not final and action != "same_issuer": sector, source = None, "unknown_prior_ticker_holder"
            elif action == "same_issuer": source = "vendor_same_issuer"
            if not isinstance(sector, str): sector, source = None, (source if source != "vendor" else "vendor_missing")
            sub = sub_of(meta.at[e, "tickers"]) if source.startswith("vendor") else None
            legacy = None
            if sector == "Communication Services":
                legacy = o["legacy_sector"] if (o is not None and isinstance(o["legacy_sector"], str)) else C.LEGACY_BY_SUB.get(sub)
            col = pd.Series(np.nan, index=idx); col.iloc[a:b + 1] = s.iloc[a:b + 1].values
            cols[f"{e}_{k}"] = col
            rows.append(dict(node=f"{e}_{k}", entity_id=e, segment=k, kept=True, reason="", start=idx[a], end=idx[b], n_days=int(col.notna().sum()),
                             name=meta.at[e, "name"], company=(o["note"] if action == "relabel" else meta.at[e, "name"]), tickers=meta.at[e, "tickers"], sector_static=sector, label_source=source,
                             sub_industry=sub, cs_legacy_sector=legacy))
    # histories joined without a gap (ticker reused by another company): date ranges inside a node that belong to a different company are masked out (configs/v2_splice_drops.csv)
    sp = pd.read_csv(C.ROOT / "configs/v2_splice_drops.csv", parse_dates=["from", "to"]); spliced = {}
    for x in sp.itertuples():
        if x.node in cols: cols[x.node].loc[x._2:x.to] = np.nan; spliced[x.node] = spliced.get(x.node, 0) + 1
    for r_ in rows:
        if r_["node"] in spliced:
            v = cols[r_["node"]].dropna(); r_.update(start=v.index[0], end=v.index[-1], n_days=int(len(v)), spliced=spliced[r_["node"]])
    nodes = pd.DataFrame(rows)
    # S&P 500 membership filter: only companies that were index members at some point (or the same issuer before/after) stay
    from . import membership as MB
    tk = r.groupby(["entity_id", "ticker"]).date.agg(["min", "max"]).reset_index()
    dec = MB.decide(nodes[nodes.kept], tk); nodes = nodes.merge(dec, on="node", how="left")
    out = nodes.kept & (nodes.membership == "never_member")
    nodes.loc[out, "kept"] = False; nodes.loc[out, "reason"] = "never S&P 500 member (membership history)"
    for n in nodes.loc[out, "node"]: cols.pop(n)
    R = pd.DataFrame(cols)
    R.to_pickle(C.V2 / "returns_by_node.pkl"); nodes.to_csv(C.V2 / "node_metadata.csv", index=False)
    nodes.drop(columns=["n_days"]).to_csv(C.V2 / "membership_audit.csv", index=False)
    C.TAB.mkdir(parents=True, exist_ok=True); MB.coverage(R, nodes, units(R.index)).to_csv(C.TAB / "membership_coverage.csv", index=False)
    return R, nodes

def load():
    return pd.read_pickle(C.V2 / "returns_by_node.pkl"), pd.read_csv(C.V2 / "node_metadata.csv", parse_dates=["start", "end"])

def quarter_ends(index):
    s = pd.Series(index); return s.groupby(s.dt.to_period("Q")).max()

def units(index):
    """All (horizon, quarter, end_pos) units with a full trailing window."""
    out = []
    for h in C.HORIZONS:
        for q, d in quarter_ends(index).items():
            pos = index.searchsorted(d, side="right")
            if pos - h >= 0: out.append((h, str(q), pos))
    return out

def pit_labels(nodes, quarter):
    """Point-in-time sector for a quarter-end snapshot (Series indexed by node; NaN = unlabelled)."""
    n = nodes[nodes.kept].set_index("node"); lab = n["sector_static"].copy()
    if quarter < C.RE_FIRST_Q: lab[lab == "Real Estate"] = "Financials"
    if quarter < C.CS_FIRST_Q:
        cs = lab == "Communication Services"; lab[cs] = n.loc[cs, "cs_legacy_sector"]
    return lab

def static_labels(nodes):
    return nodes[nodes.kept].set_index("node")["sector_static"]

if __name__ == "__main__":
    R, nodes = build(); k = nodes[nodes.kept]
    print(R.shape, "kept nodes", len(k), "dropped", (~nodes.kept).sum()); print(k.membership.value_counts().to_dict())
    print(k.label_source.value_counts().to_dict())
    print("CS nodes without legacy sector:", k[(k.sector_static == "Communication Services") & k.cs_legacy_sector.isna()][["node", "name", "tickers", "sub_industry"]].to_string())
    print(k[k.sector_static == "Communication Services"].cs_legacy_sector.value_counts().to_dict())
