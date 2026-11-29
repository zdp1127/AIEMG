"""Exact audit of dual mean-score cliffs and target-wise post hoc candidates."""
from pathlib import Path
import csv,gzip,json,hashlib,collections,platform,gc
import numpy as np
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import AllChem
import rdkit

OUT=Path(__file__).resolve().parent;ROOT=OUT.parent;DATA=OUT/'data';DATA.mkdir(exist_ok=True)
SEEDS=[42,123,333,999];SRC=ROOT/'AIEMG_dual_allseed'
RDLogger.DisableLog('rdApp.warning');RDLogger.DisableLog('rdApp.error')
def jw(name,value):(DATA/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def cw(name,rows,fields=None):
    with (DATA/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
FIELDS=['pair_id','seed','molecule_id_a','molecule_id_b','smiles_a','smiles_b','vina_a','vina_b',
        'egfr_a','egfr_b','her2_a','her2_b','tanimoto','abs_delta_vina','ACI','improvement_a_to_b',
        'delta_egfr','delta_her2','abs_delta_egfr','abs_delta_her2','aci_egfr','aci_her2',
        'mean_cliff','egfr_cliff','her2_cliff','both_targets_cliff','direction',
        'step_a','step_b','vina_calls_a','vina_calls_b','eligible_a','eligible_b',
        'observed_online','online_event_count','first_online_step','first_online_vina_calls']
def masks(ss,dd):
    aci=np.divide(dd,1-ss,out=np.zeros_like(dd),where=ss<1)
    return (ss>0)&(ss<1)&(dd>=.5-1e-12)&(aci>2),aci
def direction(x,y):
    a=0 if abs(x)<1e-12 else (1 if x>0 else -1);b=0 if abs(y)<1e-12 else (1 if y>0 else -1)
    if a*b<0:return 'opposite'
    if a==b==1:return 'both_improved'
    if a==b==-1:return 'both_worsened'
    if a==b==0:return 'unchanged'
    return 'one_unchanged'

summary=[];all_high=[];catalog=[];validation=[];provenance={};thresholds=[];trajectories=[];histograms={}
sx=np.linspace(0,1,101);dy=np.linspace(0,15,151)
for seed in SEEDS:
    print('Analyzing',seed,flush=True)
    folder=ROOT/'AIEMG_dual_allseed'/('AIEMG_dual_seed'+str(seed))
    provenance[str(seed)]={n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in ['run_manifest.json','evaluations.jsonl','summary.json']}
    man=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'));su=json.loads((folder/'summary.json').read_text())
    cfg=man['config'];assert cfg['activity_cliff_alpha1']==.5 and cfg['activity_cliff_alpha2']==2
    assert cfg['dual_docking_aggregation']=='mean_raw_then_transform'
    hashes={name:hashlib.sha256((SRC/name).read_bytes()).hexdigest()==man['source_sha256'][name]
            for name in ['ligand_design/activity_cliff.py','ligand_design/chemistry.py','ligand_design/mcts_ligand.py','ligand_design/dual_protocol.py']}
    assert hashes['ligand_design/activity_cliff.py'] and hashes['ligand_design/chemistry.py']
    records=[];statuses=collections.Counter()
    for line in (folder/'evaluations.jsonl').open(encoding='utf-8'):
        r=json.loads(line);statuses[r['status']]+=1
        if r['status']=='ok':records.append(r)
    molecules=[];index={};canonical={}
    for r in records:
        assert r['target_order']==['EGFR','HER2'] and len(r['raw_docking'])==2
        e,h=map(float,r['raw_docking']);v=(e+h)/2
        assert np.isfinite([e,h]).all() and abs(v-r['mean_raw_docking'])<1e-12
        assert r['raw_docking_by_target']=={'EGFR':e,'HER2':h}
        assert r['cliff_score_basis']=='arithmetic_mean_raw_EGFR_HER2'
        s=r['smiles']
        if s not in canonical:
            m=Chem.MolFromSmiles(s);assert m is not None
            canonical[s]=Chem.MolToSmiles(m,isomericSmiles=True,canonical=True)
        cs=canonical[s]
        if cs not in index:
            index[cs]=len(molecules)
            molecules.append(dict(seed=seed,molecule_id=r['molecule_id'],smiles=cs,egfr=e,her2=h,vina=v,
                                  step=r['step'],vina_calls=r['docking_started_total'],eligible=bool(r['final_eligible'])))
        else:
            old=molecules[index[cs]];assert old['egfr']==e and old['her2']==h
    n=len(molecules);assert n==su['unique_qualified'];catalog.extend(molecules)
    fps=[AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(m['smiles']),2,nBits=2048) for m in molecules]
    sim=np.eye(n)
    for j in range(1,n):sim[:j,j]=DataStructs.BulkTanimotoSimilarity(fps[j],fps[:j]);sim[j,:j]=sim[:j,j]
    events=np.zeros((n,n),dtype=np.int32);first_step=events.copy();first_call=events.copy()
    err_sim=err_aci=err_delta=0.;logged=0
    for r in records:
        for p in r['cliff_pairs']:
            ia=index[canonical[p['smiles1']]];ib=index[canonical[p['smiles2']]];assert ia!=ib
            a,b=molecules[ia],molecules[ib]
            assert abs(a['vina']-p['raw_docking1'])<1e-12 and abs(b['vina']-p['raw_docking2'])<1e-12
            s=sim[ia,ib];d=abs(a['vina']-b['vina']);aci=d/(1-s)
            assert 0<s<1 and d>=.5-1e-12 and aci>2
            err_sim=max(err_sim,abs(s-p['similarity']));err_aci=max(err_aci,abs(aci-p['ACI']))
            err_delta=max(err_delta,abs(a['vina']-b['vina']-p['delta']))
            i,j=sorted((ia,ib))
            if not events[i,j]:first_step[i,j]=r['step'];first_call[i,j]=r['docking_started_total']
            events[i,j]+=1;logged+=1
    assert max(err_sim,err_aci,err_delta)<1e-10
    counts=collections.Counter();tcounts={t:[0,0] for t in [0.,.3,.4,.5,.6,.7,.8,.9]};online_calls={.5:[],.7:[]}
    hist=np.zeros((100,150),dtype=np.int64);maxdiff=0.
    score=np.array([[m[k] for k in ['vina','egfr','her2']] for m in molecules])
    with gzip.open(str(DATA/('all_target_or_mean_pairs_seed%d.csv.gz'%seed)),'wt',encoding='utf-8-sig',newline='',compresslevel=6) as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader()
        for j in range(1,n):
            ss=sim[:j,j];delta=score[:j]-score[j];dd=np.abs(delta)
            mean_mask,ac0=masks(ss,dd[:,0]);egfr_mask,ac1=masks(ss,dd[:,1]);her2_mask,ac2=masks(ss,dd[:,2])
            union=mean_mask|egfr_mask|her2_mask
            hist+=np.histogram2d(ss,dd[:,0],bins=[sx,dy])[0].astype(np.int64);maxdiff=max(maxdiff,float(dd[:,0].max()))
            counts['mean_pairs']+=int(mean_mask.sum());counts['egfr_pairs']+=int(egfr_mask.sum());counts['her2_pairs']+=int(her2_mask.sum())
            counts['both_target_pairs']+=int((egfr_mask&her2_mask).sum());counts['union_pairs']+=int(union.sum())
            for t in tcounts:
                ok=mean_mask&(ss>=t);tcounts[t][0]+=int(ok.sum());tcounts[t][1]+=int((ok&(events[:j,j]>0)).sum())
            for i in np.flatnonzero(union):
                a,b=molecules[i],molecules[j];obs=bool(events[i,j]);de=float(delta[i,1]);dh=float(delta[i,2])
                assert not obs or bool(mean_mask[i])
                row=dict(pair_id='D%d_%d_%d'%(seed,a['molecule_id'],b['molecule_id']),seed=seed,
                         molecule_id_a=a['molecule_id'],molecule_id_b=b['molecule_id'],smiles_a=a['smiles'],smiles_b=b['smiles'],
                         vina_a=a['vina'],vina_b=b['vina'],egfr_a=a['egfr'],egfr_b=b['egfr'],her2_a=a['her2'],her2_b=b['her2'],
                         tanimoto=float(ss[i]),abs_delta_vina=float(dd[i,0]),ACI=float(ac0[i]),improvement_a_to_b=float(delta[i,0]),
                         delta_egfr=de,delta_her2=dh,abs_delta_egfr=float(dd[i,1]),abs_delta_her2=float(dd[i,2]),aci_egfr=float(ac1[i]),aci_her2=float(ac2[i]),
                         mean_cliff=bool(mean_mask[i]),egfr_cliff=bool(egfr_mask[i]),her2_cliff=bool(her2_mask[i]),both_targets_cliff=bool(egfr_mask[i]&her2_mask[i]),
                         direction=direction(de,dh),step_a=a['step'],step_b=b['step'],vina_calls_a=a['vina_calls'],vina_calls_b=b['vina_calls'],
                         eligible_a=a['eligible'],eligible_b=b['eligible'],observed_online=obs,online_event_count=int(events[i,j]),
                         first_online_step=int(first_step[i,j]) if obs else '',first_online_vina_calls=int(first_call[i,j]) if obs else '')
                writer.writerow(row)
                if obs:
                    counts['recovered_online']+=1
                    for t in online_calls:
                        if ss[i]>=t:online_calls[t].append(int(first_call[i,j]))
                if ss[i]>=.5:all_high.append(row)
    observed=int(np.count_nonzero(events));assert counts['recovered_online']==observed and hist.sum()==n*(n-1)//2
    hi=[r for r in all_high if r['seed']==seed]
    out=dict(seed=seed,successful_visits=len(records),unique_molecules=n,total_vina_calls=su['docking_started'],vina_seed=cfg['vina_seed'],
             logged_pair_events=logged,online_unique_pairs=observed,repeated_pair_events=logged-observed,
             posthoc_mean_pairs=counts['mean_pairs'],posthoc_egfr_pairs=counts['egfr_pairs'],posthoc_her2_pairs=counts['her2_pairs'],
             posthoc_both_target_pairs=counts['both_target_pairs'],posthoc_union_pairs=counts['union_pairs'],
             online_sim_ge_05=tcounts[.5][1],posthoc_sim_ge_05=tcounts[.5][0],online_sim_ge_07=tcounts[.7][1],posthoc_sim_ge_07=tcounts[.7][0],
             target_or_mean_sim_ge_05=len(hi),target_only_sim_ge_05=sum(not r['mean_cliff'] for r in hi),
             both_target_sim_ge_05=sum(r['both_targets_cliff'] for r in hi),max_abs_delta_vina=maxdiff,
             all_unordered_pairs=n*(n-1)//2)
    summary.append(out);histograms[str(seed)]=hist
    for t,(post,on) in tcounts.items():thresholds.append(dict(seed=seed,min_tanimoto=t,posthoc_mean_pairs=post,online_unique_pairs=on))
    for call in range(0,su['docking_started']+1,50):
        trajectories.append(dict(seed=seed,vina_calls=call,online_sim_ge_05=sum(x<=call for x in online_calls[.5]),online_sim_ge_07=sum(x<=call for x in online_calls[.7])))
    validation.append(dict(seed=seed,current_source_hash_matches=hashes,all_records_mean_of_two_targets=True,
                            max_logged_similarity_error=err_sim,max_logged_aci_error=err_aci,max_logged_delta_error=err_delta,
                            all_online_pairs_recovered=True,first_successful_target_scores_stable=True,canonical_collapses=len(canonical)-n,status_counts=dict(statuses)))
    print(json.dumps(out),flush=True)
    del records,sim,events,first_step,first_call;gc.collect()
all_high.sort(key=lambda r:(-r['tanimoto'],-r['abs_delta_vina'],r['seed'],r['molecule_id_a'],r['molecule_id_b']))
primary=[r for r in all_high if r['mean_cliff']];online=[r for r in primary if r['observed_online']]
for name,rows in [('posthoc_similarity_ge_0p5',primary),('online_similarity_ge_0p5',online),
                  ('posthoc_similarity_ge_0p7',[r for r in primary if r['tanimoto']>=.7]),
                  ('online_similarity_ge_0p7',[r for r in online if r['tanimoto']>=.7]),
                  ('all_target_or_mean_similarity_ge_0p5',all_high),('target_only_similarity_ge_0p5',[r for r in all_high if not r['mean_cliff']]),
                  ('both_targets_similarity_ge_0p5',[r for r in all_high if r['both_targets_cliff']])]:cw(name+'.csv',rows,FIELDS)
cw('summary_by_seed.csv',summary);cw('molecule_catalog.csv',catalog);cw('similarity_thresholds.csv',thresholds);cw('online_trajectories.csv',trajectories)
np.savez_compressed(str(DATA/'landscape_histograms.npz'),similarity_edges=sx,difference_edges=dy,**histograms)
jw('validation.json',validation);jw('source_sha256.json',provenance)
jw('selected_examples.json',[next(r for r in online if r['seed']==seed) for seed in SEEDS if any(r['seed']==seed for r in online)])
jw('environment.json',dict(python=platform.python_version(),rdkit=rdkit.__version__,numpy=np.__version__,
                           fingerprint='Morgan radius 2, 2048 bits, useChirality=False',target_order=['EGFR','HER2'],
                           primary_cliff_basis='arithmetic mean of raw EGFR/HER2',targetwise_analysis='post hoc only',
                           alpha1=.5,alpha2=2,scope='within seed, complete successful target pairs, canonical unique molecules'))
print('High-similarity mean / online / union',len(primary),len(online),len(all_high),flush=True)
