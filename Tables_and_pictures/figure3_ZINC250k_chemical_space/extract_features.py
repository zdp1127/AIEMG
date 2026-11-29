"""All parseable generated molecules and the complete clean ZINC reference.
Retains charge, salts, tautomers and stereochemistry; no docking or quality filter.
"""
from pathlib import Path
import json,csv,gzip,pickle,hashlib,collections,array,platform
import numpy as np
from scipy import sparse
from rdkit import Chem,RDLogger
from rdkit.Chem import AllChem,Descriptors,Crippen,Lipinski,rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
import rdkit

OUT=Path(__file__).resolve().parent;ROOT=OUT.parent;DATA=OUT/'data';CACHE=OUT/'cache'
for p in [DATA,CACHE]:p.mkdir(parents=True,exist_ok=True)
RDLogger.DisableLog('rdApp.warning');RDLogger.DisableLog('rdApp.error')
SEEDS=[42,123,333,999]
PROPS=['mw','logp','tpsa','hbd','hba','rotb','rings','fsp3','formal_charge']
FIELDS=['smiles','scaffold']+PROPS
reference=ROOT/'...\data/250k_rndm_zinc_drugs_clean.smi'

def jwrite(name,value):
    (DATA/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def canonical_mol(value):
    if not isinstance(value,str) or not value.strip():return None,None,'missing_sequence'
    mol=Chem.MolFromSmiles(value)
    if mol is None or mol.GetNumAtoms()==0:return None,None,'unparseable_smiles'
    smi=Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
    # A few legacy aromatic representations do not survive SMILES round-tripping.
    parsed=Chem.MolFromSmiles(smi)
    if parsed is None:return None,None,'canonical_roundtrip_failed'
    return smi,parsed,None

def features(s,m):
    return dict(smiles=s,scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=m,includeChirality=True),
                mw=Descriptors.MolWt(m),logp=Crippen.MolLogP(m),tpsa=rdMolDescriptors.CalcTPSA(m),
                hbd=Lipinski.NumHDonors(m),hba=Lipinski.NumHAcceptors(m),rotb=Lipinski.NumRotatableBonds(m),
                rings=rdMolDescriptors.CalcNumRings(m),fsp3=rdMolDescriptors.CalcFractionCSP3(m),formal_charge=Chem.GetFormalCharge(m))

def save_features(name,source):
    indices=array.array('I');indptr=[0];binary=[];count=0
    path=DATA/(name+'_features.csv.gz')
    with gzip.open(str(path),'wt',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader()
        for s,m in source:
            row=features(s,m);writer.writerow(row)
            fp=AllChem.GetMorganFingerprintAsBitVect(m,2,nBits=2048,useChirality=False)
            indices.extend(fp.GetOnBits());indptr.append(len(indices));binary.append(fp.ToBinary())
            count+=1
            if count%10000==0:print(name,'molecules',count,flush=True)
    idx=np.frombuffer(indices,dtype=np.uint32).astype(np.int32)
    matrix=sparse.csr_matrix((np.ones(len(idx),dtype=np.float64),idx,np.array(indptr,dtype=np.int32)),shape=(count,2048))
    sparse.save_npz(str(CACHE/(name+'_fingerprints.npz')),matrix)
    with (CACHE/(name+'_fingerprints.pkl')).open('wb') as f:pickle.dump(binary,f,protocol=4)
    return count

source_hashes={};gen={};visits=[];audit=[];exclusions=[]
for seed in SEEDS:
    folder=ROOT/'AIEMG_allseed'/('AIEMG_seed'+str(seed))
    source_hashes[str(seed)]={n:hashlib.sha256((folder/n).read_bytes()).hexdigest() for n in ['evaluations.jsonl','run_manifest.json']}
    man=json.loads((folder/'run_manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(reference.read_bytes()).hexdigest()==man['model_manifest']['corpus_sha256']
    counter=collections.Counter();seed_smiles=set();status_counts=collections.Counter()
    for line in (folder/'evaluations.jsonl').open(encoding='utf-8'):
        r=json.loads(line);counter['total_records']+=1;status_counts[r['status']]+=1
        raw=r.get('smiles') or r.get('generated_smiles')
        smi,mol,error=canonical_mol(raw)
        if error:
            counter[error]+=1;exclusions.append(dict(seed=seed,molecule_id=r['molecule_id'],status=r['status'],reason=error,source_smiles=raw))
            continue
        counter['included_records']+=1;seed_smiles.add(smi)
        if smi not in gen:gen[smi]=dict(seeds=set(),statuses=set(),records=0,successful=False,final_eligible=False)
        x=gen[smi];x['seeds'].add(seed);x['statuses'].add(r['status']);x['records']+=1
        x['successful']|=r['status']=='ok';x['final_eligible']|=bool(r.get('final_eligible',False))
        visits.append(dict(seed=seed,molecule_id=r['molecule_id'],status=r['status'],smiles=smi,
                           vina_calls=r['docking_started_total'],final_eligible=bool(r.get('final_eligible',False))))
    audit.append(dict(seed=seed,unique_valid_molecules=len(seed_smiles),status_counts=dict(status_counts),**dict(counter)))
    print('Generated seed',seed,json.dumps(dict(counter)),flush=True)

with (DATA/'generated_record_map.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(visits[0]));w.writeheader();w.writerows(visits)
with (DATA/'generated_membership.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['smiles','seeds','statuses','record_count','successful','final_eligible']);w.writeheader()
    for s in sorted(gen):
        x=gen[s];w.writerow(dict(smiles=s,seeds=';'.join(map(str,sorted(x['seeds']))),statuses=';'.join(sorted(x['statuses'])),
                                 record_count=x['records'],successful=x['successful'],final_eligible=x['final_eligible']))
jwrite('generation_audit.json',audit);jwrite('excluded_generated_records.json',exclusions)
ng=save_features('aiemg',((s,Chem.MolFromSmiles(s)) for s in sorted(gen)))
ref_audit=collections.Counter();ref_seen=set();ref_excluded=[]
def reference_molecules():
    for line_no,line in enumerate(reference.open(encoding='utf-8'),1):
        ref_audit['rows']+=1
        raw=line.strip().split()[0] if line.strip() else None
        s,m,error=canonical_mol(raw)
        if error:
            ref_audit[error]+=1;ref_excluded.append(dict(line=line_no,reason=error,source_smiles=raw));continue
        ref_audit['valid_rows']+=1
        if s in ref_seen:ref_audit['duplicate_canonical_rows']+=1;continue
        ref_seen.add(s);yield s,m
nz=save_features('zinc',reference_molecules())
ref_audit['unique_valid_molecules']=nz
jwrite('reference_audit.json',dict(path=str(reference),sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),**dict(ref_audit)))
jwrite('excluded_reference_records.json',ref_excluded);jwrite('source_sha256.json',source_hashes)
jwrite('extraction_environment.json',dict(python=platform.python_version(),rdkit=rdkit.__version__,numpy=np.__version__,
                                         generated_unique=ng,reference_unique=nz,features=PROPS,
                                         fingerprint=dict(radius=2,nBits=2048,useChirality=False),
                                         standardization='canonical isomeric SMILES; retain charge, salts, tautomers; require roundtrip parseability'))
print('Extraction complete',ng,nz,flush=True)
