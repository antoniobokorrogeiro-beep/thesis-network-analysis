# Does the partial layer fail because N > T? Re-estimate on random subsets with N well below T.
import sys, zlib, numpy as np, pandas as pd, igraph as ig, leidenalg
from sklearn.covariance import LedoitWolf
from sklearn.metrics import adjusted_mutual_info_score as AMI
import pathlib; REPO=str(pathlib.Path(__file__).resolve().parents[2]); sys.path.insert(0,REPO)
from pipeline_v2 import universe as U
from pipeline_v2.networks import window, market_residuals, tmfg_arrays
R=pd.read_pickle(f'{REPO}/data/processed/v2/returns_by_node.pkl'); meta=pd.read_csv(f'{REPO}/data/processed/v2/node_metadata.csv')
w,k,H,NS=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); DRAWS=4
units=[u for u in U.units(R.index) if u[0]==H]
def part(corr,nodes,ab):
    e,wt,_=tmfg_arrays(corr,nodes,ab); G=ig.Graph(n=len(nodes),edges=e.tolist())
    return [np.array(leidenalg.find_partition(G,leidenalg.ModularityVertexPartition,weights=wt.tolist(),seed=s).membership) for s in range(5)], e
def pc_from_prec(P):
    P=np.array(P,copy=True); d=np.sqrt(np.diag(P)); pc=-P/np.outer(d,d); np.fill_diagonal(pc,1); return np.clip(pc,-1,1)
rows=[]
for _,q,pos in units[w::k]:
    X=window(R,pos,H); lab=U.pit_labels(meta,q).reindex(X.columns); X=X.loc[:,lab.notna().values]; lab=lab.dropna()
    rng=np.random.default_rng(zlib.crc32(f'{q}-{H}-{NS}'.encode()))
    for d in range(DRAWS):
        idx=np.sort(rng.choice(X.shape[1],NS,replace=False)); Xs=X.iloc[:,idx].to_numpy(float); nodes=list(X.columns[idx]); y=lab.iloc[idx].to_numpy()
        Xs=np.array(Xs,copy=True); Cp=np.corrcoef(Xs.T); Cr=np.corrcoef(market_residuals(Xs).T)
        Ps=pc_from_prec(np.linalg.inv(np.cov(Xs.T)))              # plain sample partial (N<T, invertible)
        Pl=pc_from_prec(np.linalg.inv(LedoitWolf().fit(Xs).covariance_))
        iu=np.triu_indices(NS,1); same=(y[:,None]==y[None,:])[iu]
        for name,Cm,ab in (('pearson',Cp,False),('resid',Cr,False),('partial_sample',Ps,True),('partial_lw',Pl,True)):
            parts,e=part(Cm,nodes,ab)
            hom=(y[e[:,0]]==y[e[:,1]]).mean()
            v=np.abs(Cm[iu]) if ab else Cm[iu]; top=np.argsort(-v)[:3*NS-6]
            rows.append((q,d,name,np.mean([AMI(y,p) for p in parts]),hom,same[top].mean(),same.mean(),np.abs(Cm[iu]).mean()))
pd.DataFrame(rows,columns=['quarter','draw','layer','ami','edge_homophily','top_pairs_within','random_within','mean_abs']).to_csv(f'pc_{H}_{NS}_{w}.csv',index=False)
