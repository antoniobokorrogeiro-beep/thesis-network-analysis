import sys, numpy as np, pandas as pd, igraph as ig, leidenalg
from sklearn.metrics import adjusted_mutual_info_score as AMI, normalized_mutual_info_score as NMI, adjusted_rand_score as ARI
import pathlib; REPO=str(pathlib.Path(__file__).resolve().parents[2]); sys.path.insert(0,REPO)
from pipeline_v2 import universe as U
meta=pd.read_csv(f'{REPO}/data/processed/v2/node_metadata.csv')
qs=[f'{y}Q{q}' for y in range(2004,2025) for q in range(1,5)][2:]
w,k=int(sys.argv[1]),int(sys.argv[2])
GAM=[0.5,0.75,1.0,1.5,2.0,3.0]; rows=[]
for q in qs[w::k]:
    z=np.load(f'{REPO}/data/processed/v2/networks/126/{q}.npz'); nodes=z['nodes']; n=len(nodes)
    lab=U.pit_labels(meta,q).reindex(nodes); ok=lab.notna().to_numpy(); y=lab[ok].to_numpy()
    for layer in ('pearson','resid','null'):
        e=z[f'{layer}_edges']; wt=z[f'{layer}_w'].astype(float).tolist()
        G=ig.Graph(n=n,edges=e.tolist())
        for g in GAM:
            for s in range(10):
                p=leidenalg.find_partition(G,leidenalg.RBConfigurationVertexPartition,weights=wt,resolution_parameter=g,seed=s)
                m=np.array(p.membership)[ok]
                rows.append((q,layer,g,s,len(set(p.membership)),AMI(y,m),NMI(y,m),ARI(y,m)))
pd.DataFrame(rows,columns=['quarter','layer','gamma','seed','n_comm','ami','nmi','ari']).to_csv(f'res_{w}.csv',index=False)
