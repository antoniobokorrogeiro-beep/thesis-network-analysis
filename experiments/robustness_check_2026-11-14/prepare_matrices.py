import pandas as pd, numpy as np, sys
root = sys.argv[1]
r = pd.read_csv(f'{root}/data/raw/all_price_chunks_and_rescue.csv', parse_dates=['date'])
# (b) entity-keyed, unfiltered, unimputed
ent = r.pivot_table(index='date', columns='entity_id', values='return_daily', aggfunc='mean').sort_index()
ent.to_pickle('ent_matrix.pkl')
meta = r.sort_values('date').groupby('entity_id').agg(ticker=('ticker','last'), name=('entity_name','last'), sector=('gics_sector','last'), first=('date','min'), last=('date','max'), n=('date','size'))
meta.to_csv('ent_meta.csv')
# (a) pipeline replica: ticker-keyed, global 20% filter, ffill(5)+median
tk = r.pivot_table(index='date', columns='ticker', values='return_daily', aggfunc='mean').sort_index()
miss = tk.isna().mean()
tk = tk.loc[:, miss[miss<=0.2].index]
tk = tk.ffill(limit=5)
tk = tk.apply(lambda c: c.fillna(c.median()))
tk.to_pickle('pipe_matrix.pkl')
ref = pd.read_csv(f'{root}/data/raw/GICS_Master_list.csv')
ref = ref.rename(columns={'Ticker':'ticker','GICS Sector':'sector'})[['ticker','sector']].drop_duplicates('ticker')
ref.to_csv('pipe_meta.csv', index=False)
print(ent.shape, tk.shape, meta.sector.isna().sum(), len(meta))
# how many entity-quarters are alive per quarter end with >=95% coverage in trailing 126d
idx = ent.index
qe = pd.Series(idx).groupby(pd.Series(idx).dt.to_period('Q')).max()
out=[]
for q,d in qe.items():
    pos = idx.searchsorted(d, side='right'); 
    if pos-126<0: continue
    w = ent.iloc[pos-126:pos]
    out.append((str(q), int((w.notna().mean()>=0.95).sum())))
print(out[::6])
