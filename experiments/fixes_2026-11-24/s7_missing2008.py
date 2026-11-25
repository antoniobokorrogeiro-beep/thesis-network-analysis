"""Fix E3: which index constituents are absent from the 126-day networks in the 2007Q4-2009Q4 windows, and how many are Financials."""
from common import *
from pipeline_v2 import membership as MB
R, meta = U.load(); dates, sets, spans = MB.load_history(); dates_arr = np.array(dates, dtype="datetime64[ns]"); m = meta[meta.kept].set_index("node")
tick = {n: [t.replace("-", ".") for t in str(a).split("/")] + ([b] if isinstance(b, str) and c == "member_alias" else []) for n, a, b, c in zip(m.index, m.node_tickers, m.file_ticker, m.membership)}
allnode_t = {}
for n, ts in tick.items():
    for t in ts: allnode_t.setdefault(t, n)
rows = []; miss_rows = []
for h, q, pos in U.units(R.index):
    if h != 126 or not ("2007Q4" <= q <= "2009Q4"): continue
    w = R.iloc[pos - h:pos]; nodes = set(w.columns[w.notna().all()]); d = R.index[pos - 1]; cur = sets[int(np.searchsorted(dates_arr, np.datetime64(d), side="right")) - 1]
    present = {t for n in nodes for t in tick[n]}; missing = sorted(t for t in cur if t not in present)
    lab = pit_labels_2023(meta, q)
    fin_in = sum(1 for n in nodes if lab.get(n) == "Financials" and any(t in cur for t in tick[n]))
    for t in missing:
        nd = allnode_t.get(t); why = "in panel but not complete in this window (delisted / gap)" if nd else "not in vendor panel"
        miss_rows.append(dict(quarter=q, ticker=t, node=nd or "", company=m.at[nd, "company"] if nd else "", sector=lab.get(nd, "") if nd else "", reason=why))
    rows.append(dict(quarter=q, window_end=d.date(), index=len(cur), missing=len(missing), financials_in_network_and_index=fin_in))
pd.DataFrame(miss_rows).to_csv(OUT / "missing_constituents_2008.csv", index=False); r = pd.DataFrame(rows); print(r.to_string(index=False))
mr = pd.DataFrame(miss_rows); u = mr.drop_duplicates("ticker")[["ticker", "company", "sector", "reason"]]; print(len(u), "distinct missing tickers"); print(u.to_string(index=False))
