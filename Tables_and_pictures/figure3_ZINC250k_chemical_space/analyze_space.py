"""Exact reference-fitted PCA and exhaustive nearest-reference Tanimoto search."""
from pathlib import Path
import json,pickle,gc,time,platform
import numpy as np
import pandas as pd
from scipy import sparse,linalg
import scipy
from rdkit import DataStructs
from concurrent.futures import ThreadPoolExecutor

OUT=Path(__file__).resolve().parent;DATA=OUT/'data';CACHE=OUT/'cache'
PROPS=['mw','logp','tpsa','hbd','hba','rotb','rings','fsp3']
SEEDS=[42,123,333,999]
def jwrite(name,value): (DATA/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def cwrite(name,value): value.to_csv(DATA/name,index=False,encoding='utf-8-sig',compression='infer')
zinc=pd.read_csv(DATA/'zinc_features.csv.gz',keep_default_na=False)
gen=pd.read_csv(DATA/'aiemg_features.csv.gz',keep_default_na=False)
membership=pd.read_csv(DATA/'generated_membership.csv',keep_default_na=False)
assert gen.smiles.tolist()==membership.smiles.tolist()
for k in ['seeds','statuses','record_count','successful','final_eligible']:gen[k]=membership[k]
zinc.insert(0,'reference_id',['Z%06d'%(i+1) for i in range(len(zinc))])

def principal_components(cov,n):
    vals,vec=linalg.eigh(cov,subset_by_index=[cov.shape[0]-n,cov.shape[0]-1])
    vals=vals[::-1];vec=vec[:,::-1]
    for i in range(n):
        if vec[np.argmax(np.abs(vec[:,i])),i]<0:vec[:,i]*=-1
    assert np.allclose(vec.T.dot(vec),np.eye(n),atol=1e-8)
    return vals,vec

print('Exact fingerprint covariance and PCA',flush=True)
xz=sparse.load_npz(str(CACHE/'zinc_fingerprints.npz'))
xg=sparse.load_npz(str(CACHE/'aiemg_fingerprints.npz'))
n=len(zinc);mean=np.asarray(xz.mean(axis=0)).ravel()
cov=(xz.T@xz).toarray();cov-=n*np.outer(mean,mean);cov/=(n-1)
eigenvalues,components=principal_components(cov,20)
fp_ratio=eigenvalues/np.trace(cov)
zc=xz.dot(components[:,:2])-mean.dot(components[:,:2])
gc_=xg.dot(components[:,:2])-mean.dot(components[:,:2])
assert np.allclose(zc.mean(axis=0),0,atol=1e-10)
assert np.allclose(zc.var(axis=0,ddof=1),eigenvalues[:2],rtol=1e-7)
for i in range(2): zinc['fp_pc%d'%(i+1)]=zc[:,i];gen['fp_pc%d'%(i+1)]=gc_[:,i]
np.savez_compressed(str(DATA/'fingerprint_pca_model.npz'),mean=mean,components=components,
                    eigenvalues=eigenvalues,explained_variance_ratio=fp_ratio)
del xz,xg,cov,zc,gc_;gc.collect()
print('Fingerprint first two variance',fp_ratio[:2],flush=True)

z=zinc[PROPS].to_numpy(float);g=gen[PROPS].to_numpy(float)
pm=z.mean(axis=0);ps=z.std(axis=0,ddof=0);assert np.all(ps>0)
zs=(z-pm)/ps;gs=(g-pm)/ps
pcov=np.cov(zs,rowvar=False);pvalues,pcomponents=principal_components(pcov,len(PROPS));p_ratio=pvalues/np.trace(pcov)
zp=zs@pcomponents[:,:2];gp=gs@pcomponents[:,:2]
for i in range(2):zinc['prop_pc%d'%(i+1)]=zp[:,i];gen['prop_pc%d'%(i+1)]=gp[:,i]
assert np.allclose(zp.var(axis=0,ddof=1),pvalues[:2],rtol=1e-8)
np.savez_compressed(str(DATA/'descriptor_pca_model.npz'),mean=pm,scale=ps,components=pcomponents,
                    eigenvalues=pvalues,explained_variance_ratio=p_ratio,descriptors=np.array(PROPS))
cwrite('descriptor_loadings.csv',pd.DataFrame(dict(descriptor=PROPS,zinc_mean=pm,zinc_sd=ps,PC1=pcomponents[:,0],PC2=pcomponents[:,1])))
print('Descriptor first two variance',p_ratio[:2],flush=True)

reference_s=set(zinc.smiles);reference_sc=set(x for x in zinc.scaffold if x)
gen['exact_smiles_match']=gen.smiles.isin(reference_s)
gen['scaffold_in_zinc']=gen.scaffold.isin(reference_sc)&gen.scaffold.ne('')
gen['nonempty_scaffold']=gen.scaffold.ne('')
cwrite('zinc_coordinates.csv.gz',zinc)
cwrite('aiemg_coordinates.csv',gen)

print('Building inverted bit index for exhaustive nearest-reference comparison',flush=True)
reference_matrix=sparse.load_npz(str(CACHE/'zinc_fingerprints.npz'))
reference_bit_counts=np.diff(reference_matrix.indptr).astype(np.int32)
reference_matrix=reference_matrix.tocsc()
postings=[reference_matrix.indices[reference_matrix.indptr[b]:reference_matrix.indptr[b+1]] for b in range(2048)]
with (CACHE/'aiemg_fingerprints.pkl').open('rb') as f:gfp=[DataStructs.ExplicitBitVect(x) for x in pickle.load(f)]
assert reference_matrix.shape[0]==len(zinc) and len(gfp)==len(gen)
query_bits=[list(fp.GetOnBits()) for fp in gfp]
def all_similarities(bits):
    intersections=np.bincount(np.concatenate([postings[b] for b in bits]),minlength=len(zinc))
    return intersections/(reference_bit_counts+len(bits)-intersections)
def nearest(bits):
    sims=all_similarities(bits);best=int(np.argmax(sims))
    return best,float(sims[best])
# Independent numerical check against RDKit on complete reference vectors.
with (CACHE/'zinc_fingerprints.pkl').open('rb') as f:zfp=[DataStructs.ExplicitBitVect(x) for x in pickle.load(f)]
max_similarity_error=0.
for i in np.linspace(0,len(gfp)-1,9,dtype=int):
    reference_scores=np.asarray(DataStructs.BulkTanimotoSimilarity(gfp[i],zfp))
    max_similarity_error=max(max_similarity_error,float(np.max(np.abs(all_similarities(query_bits[i])-reference_scores))))
assert max_similarity_error==0.
del zfp;gc.collect()
start=time.time();nn_index=[];nn_sim=[]
with ThreadPoolExecutor(max_workers=2) as executor:
    for i,(best,value) in enumerate(executor.map(nearest,query_bits)):
        nn_index.append(best);nn_sim.append(value)
        if (i+1)%250==0:print('Nearest-reference',i+1,'/',len(gfp),'seconds',round(time.time()-start,1),flush=True)
gen['nearest_zinc_tanimoto']=nn_sim
gen['nearest_zinc_id']=[zinc.reference_id.iloc[i] for i in nn_index]
gen['nearest_zinc_smiles']=[zinc.smiles.iloc[i] for i in nn_index]
assert all(sim==1 for sim in gen.loc[gen.exact_smiles_match,'nearest_zinc_tanimoto'])
cwrite('aiemg_coordinates.csv',gen)
cwrite('nearest_zinc_neighbors.csv',gen[['smiles','seeds','nearest_zinc_id','nearest_zinc_smiles','nearest_zinc_tanimoto','exact_smiles_match']])

summaries=[]
for seed in ['pooled']+SEEDS:
    sub=gen if seed=='pooled' else gen[gen.seeds.astype(str).str.split(';').apply(lambda s:str(seed) in s)]
    ns=int(sub.nonempty_scaffold.sum());nn=sub.nearest_zinc_tanimoto.to_numpy()
    summaries.append(dict(seed=seed,n_unique=len(sub),exact_matches=int(sub.exact_smiles_match.sum()),
                           exact_novelty=1-sub.exact_smiles_match.mean(),nonempty_scaffolds=ns,
                           scaffold_novelty=1-sub.scaffold_in_zinc.sum()/ns,
                           median_nearest_tanimoto=float(np.median(nn)),q25_nearest_tanimoto=float(np.quantile(nn,.25)),
                           q75_nearest_tanimoto=float(np.quantile(nn,.75)),nearest_ge_07=int((nn>=.7).sum()),
                           nearest_ge_08=int((nn>=.8).sum()),nearest_ge_09=int((nn>=.9).sum())))
cwrite('comparison_summary.csv',pd.DataFrame(summaries))
prop_summary=[]
for group,df in [('ZINC250k',zinc),('AIEMG',gen)]:
    for key in PROPS+['formal_charge']:
        v=df[key].to_numpy(float)
        prop_summary.append(dict(group=group,property=key,n=len(v),mean=float(v.mean()),sd=float(v.std(ddof=1)),
                                 median=float(np.median(v)),q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75))))
cwrite('property_summary.csv',pd.DataFrame(prop_summary))
jwrite('projection_metadata.json',dict(reference_fit='all canonical-unique clean ZINC molecules; no generated molecules in fit',
                                      n_zinc=len(zinc),n_aiemg=len(gen),method='exact centered PCA via covariance eigendecomposition',
                                      fingerprint_pca_variance=fp_ratio.tolist(),descriptor_pca_variance=p_ratio.tolist(),
                                      descriptors=PROPS,standardization='fingerprints centered only; descriptors centered and scaled using ZINC statistics',
                                      nearest_neighbors='exhaustive Morgan Tanimoto using inverted bit index over every unique ZINC reference; no approximate search',
                                      nearest_neighbor_seconds=time.time()-start,python=platform.python_version(),scipy=scipy.__version__))
jwrite('analysis_validation.json',dict(all_molecules_projected=True,no_sampling=True,pca_reference_scores_centered=True,
                                       pca_projected_variance_matches_eigenvalues=True,components_orthonormal=True,
                                       exact_smiles_matches_have_unit_tanimoto=True,inverted_index_vs_rdkit_max_error=max_similarity_error,
                                       n_zinc=len(zinc),n_aiemg=len(gen)))
print('Analysis complete',json.dumps(summaries[0]),flush=True)
