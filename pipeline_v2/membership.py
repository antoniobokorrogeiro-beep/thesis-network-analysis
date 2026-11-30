"""S&P 500 membership filter. Source: fja05680/sp500 'S&P 500 Historical Components & Changes (Updated).csv' (MIT licence),
one row per change date with the full ticker list. Tickers there follow the security's final symbol (LEHMQ, AABA, KDP ...),
so a node is matched (i) directly, when one of its own tickers is in the index during the node's life, or (ii) through
configs/v2_membership_overrides.csv, where every alias / same-issuer claim names a ticker that must exist in the source file."""
import csv, collections, numpy as np, pandas as pd
from . import config as C

SRC = C.ROOT / "data/raw/sp500_membership/sp500_historical_components.csv"
OVR = C.ROOT / "configs/v2_membership_overrides.csv"

def load_history():
    csv.field_size_limit(10 ** 9); rows = list(csv.reader(open(SRC)))[1:]
    dates = [pd.Timestamp(r[0]) for r in rows]; sets = [frozenset(t.strip() for t in r[1].split(",")) for r in rows]
    where = collections.defaultdict(list)
    for i, s in enumerate(sets):
        for t in s: where[t].append(i)
    spans = {}
    for t, ix in where.items():
        out = []; start = prev = ix[0]
        for i in ix[1:]:
            if i != prev + 1: out.append((dates[start], dates[prev])); start = i
            prev = i
        out.append((dates[start], dates[prev])); spans[t] = out
    return dates, sets, spans

def in_index(spans, ticker, a, b):
    """True if `ticker` is an index member at some date in [a, b]."""
    return any(s <= b and e >= a for s, e in spans.get(ticker.replace("-", "."), []))

def decide(nodes, ticker_ranges):
    """nodes: DataFrame(node, entity_id, start, end). ticker_ranges: DataFrame(entity_id, ticker, min, max). Returns one row per node."""
    _, _, spans = load_history(); ov = pd.read_csv(OVR).set_index("node"); rows = []
    for x in nodes.itertuples():
        segt = ticker_ranges[(ticker_ranges.entity_id == x.entity_id) & (ticker_ranges["min"] <= x.end) & (ticker_ranges["max"] >= x.start)].ticker.tolist()
        direct = [t for t in segt if in_index(spans, t, x.start, x.end)]
        if direct: decision, evid, ft = "member_direct", "ticker in index during node life", direct[0]
        elif x.node in ov.index:
            o = ov.loc[x.node]; ft = o.file_ticker
            if o.decision == "member_alias": ok = in_index(spans, ft, x.start, x.end)
            else: ok = ft in spans
            if not ok: raise ValueError(f"membership override for {x.node} is not supported by the source file ({ft})")
            decision, evid = o.decision, o.note
        else: decision, evid, ft = "never_member", "no ticker of this node is in the index during its life", ""
        rows.append(dict(node=x.node, node_tickers="/".join(segt), membership=decision, file_ticker=ft, evidence=evid))
    return pd.DataFrame(rows)

def coverage(R, meta, units):
    """Per window: index size at the window end, nodes in the window, and nodes that are index members on that date."""
    dates, sets, spans = load_history(); dates_arr = np.array(dates, dtype="datetime64[ns]"); m = meta[meta.kept].set_index("node"); rows = []
    tick = {n: [t.replace("-", ".") for t in str(a).split("/")] + ([b] if isinstance(b, str) and c == "member_alias" else []) for n, a, b, c in zip(m.index, m.node_tickers, m.file_ticker, m.membership)}
    for h, q, pos in units:
        w = R.iloc[pos - h:pos]; nodes = w.columns[w.notna().all()]; d = R.index[pos - 1]; cur = sets[int(np.searchsorted(dates_arr, np.datetime64(d), side="right")) - 1]
        mem = sum(any(t in cur for t in tick[n]) for n in nodes)
        rows.append(dict(horizon=h, quarter=q, window_end=d.date(), index_constituents=len(cur), nodes=len(nodes), nodes_in_index_at_end=mem, coverage_of_index=mem / len(cur), share_of_nodes_in_index=mem / len(nodes)))
    return pd.DataFrame(rows)
