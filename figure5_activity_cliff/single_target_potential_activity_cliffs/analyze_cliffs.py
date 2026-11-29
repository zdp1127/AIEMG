
from pathlib import Path
import json, csv, gzip, hashlib, sys, platform, collections, math
import numpy as np
import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFMCS, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DATA = OUT / 'data'
STRUCT = OUT / 'structures'
for p in [DATA, STRUCT]: p.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 333, 999]
DEPICT_ONLY = '--depict-only' in sys.argv
RDLogger.DisableLog('rdApp.warning')
RDLogger.DisableLog('rdApp.error')
FIELDS = ['pair_id', 'seed', 'molecule_id_a', 'molecule_id_b', 'smiles_a', 'smiles_b',
          'vina_a', 'vina_b', 'tanimoto', 'abs_delta_vina', 'ACI', 'improvement_a_to_b',
          'step_a', 'step_b', 'vina_calls_a', 'vina_calls_b', 'eligible_a', 'eligible_b',
          'observed_online', 'online_event_count', 'first_online_step', 'first_online_vina_calls']

def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

summaries, validations, high_pairs, thresholds, trajectories, all_molecules = [], [], [], [], [], []
histograms = {}
source_hashes = {}
sx = np.linspace(0, 1, 101)
dy = np.linspace(0, 12, 121)
source_path = ROOT / '2026.10.10版本' / 'ligand_design'
source_hash = hashlib.sha256((source_path / 'activity_cliff.py').read_bytes()).hexdigest()
chem_hash = hashlib.sha256((source_path / 'chemistry.py').read_bytes()).hexdigest()

for seed in ([] if DEPICT_ONLY else SEEDS):
    print('Analyzing seed', seed, flush=True)
    folder = ROOT / 'AIEMG_allseed' / ('AIEMG_seed' + str(seed))
    source_hashes[str(seed)] = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                              for name in ['evaluations.jsonl', 'run_manifest.json']}
    manifest = json.loads((folder / 'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['source_sha256']['ligand_design/activity_cliff.py'] == source_hash
    assert manifest['source_sha256']['ligand_design/chemistry.py'] == chem_hash
    alpha1 = manifest['config']['activity_cliff_alpha1']
    alpha2 = manifest['config']['activity_cliff_alpha2']
    assert alpha1 == .5 and alpha2 == 2
    records = []
    for line in (folder / 'evaluations.jsonl').open(encoding='utf-8'):
        r = json.loads(line)
        if r['status'] == 'ok': records.append(r)
    molecules, by_smiles, canonical_map = [], {}, {}
    for r in records:
        s = r['smiles']
        if s not in canonical_map:
            mol = Chem.MolFromSmiles(s)
            assert mol is not None
            canonical_map[s] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        cs = canonical_map[s]
        if cs not in by_smiles:
            by_smiles[cs] = len(molecules)
            molecules.append(dict(seed=seed, molecule_id=r['molecule_id'], smiles=cs,
                                  vina=float(r['raw_docking'][0]), step=r['step'],
                                  vina_calls=r['docking_started_total'], eligible=bool(r['final_eligible'])))
        else:
            assert abs(molecules[by_smiles[cs]]['vina'] - r['raw_docking'][0]) < 1e-10, ('score drift', seed, cs)
    all_molecules.extend(molecules)
    n = len(molecules)
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(r['smiles']), 2, nBits=2048) for r in molecules]
    similarities = np.eye(n, dtype=np.float64)
    for j in range(1, n):
        v = DataStructs.BulkTanimotoSimilarity(fps[j], fps[:j])
        similarities[j, :j] = v; similarities[:j, j] = v
    events = np.zeros((n, n), dtype=np.int32)
    first_step = np.zeros((n, n), dtype=np.int32)
    first_call = np.zeros((n, n), dtype=np.int32)
    err_sim = err_aci = err_delta = 0.
    logged_events = first_visit_events = 0
    seen_visits = set()
    for r in records:
        fresh = r['smiles'] not in seen_visits
        seen_visits.add(r['smiles'])
        if fresh: first_visit_events += len(r['cliff_pairs'])
        for p in r['cliff_pairs']:
            ia = by_smiles[canonical_map[p['smiles1']]]
            ib = by_smiles[canonical_map[p['smiles2']]]
            assert ia != ib
            sim = similarities[ia, ib]
            a, b = molecules[ia], molecules[ib]
            assert abs(a['vina'] - p['raw_docking1']) < 1e-10
            assert abs(b['vina'] - p['raw_docking2']) < 1e-10
            diff = abs(a['vina'] - b['vina'])
            aci = diff / (1 - sim)
            assert 0 < sim < 1 and diff >= alpha1 - 1e-12 and aci > alpha2
            err_sim = max(err_sim, abs(p['similarity'] - sim))
            err_aci = max(err_aci, abs(p['ACI'] - aci))
            err_delta = max(err_delta, abs(p['delta'] - (a['vina'] - b['vina'])))
            i, j = sorted((ia, ib))
            if events[i, j] == 0:
                first_step[i, j] = r['step']; first_call[i, j] = r['docking_started_total']
            events[i, j] += 1
            logged_events += 1
    assert max(err_sim, err_aci, err_delta) < 1e-10
    observed = int(np.count_nonzero(events))
    counts = collections.Counter()
    bins = np.zeros((len(sx)-1, len(dy)-1), dtype=np.int64)
    threshold_counts = {t: [0, 0] for t in [0., .3, .4, .5, .6, .7, .8, .9]}
    online_calls = {t: [] for t in [0., .5, .7]}
    max_diff = 0.
    with gzip.open(str(DATA / ('all_code_pairs_seed%d.csv.gz' % seed)), 'wt', encoding='utf-8-sig', newline='', compresslevel=6) as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for j in range(1, n):
            b = molecules[j]
            ss = similarities[:j, j]
            dd = np.abs(np.array([x['vina'] for x in molecules[:j]]) - b['vina'])
            bins += np.histogram2d(ss, dd, bins=[sx, dy])[0].astype(np.int64)
            max_diff = max(max_diff, float(dd.max()))
            counts['fingerprint_identical_pairs'] += int(np.count_nonzero(ss == 1))
            safe = (ss > 0) & (ss < 1) & (dd >= alpha1 - 1e-12)
            ai = np.divide(dd, 1-ss, out=np.zeros_like(dd), where=ss < 1)
            keep = safe & (ai > alpha2)
            for t in threshold_counts:
                ok = keep & (ss >= t)
                threshold_counts[t][0] += int(ok.sum())
                threshold_counts[t][1] += int(np.count_nonzero(ok & (events[:j, j] > 0)))
            for i in np.flatnonzero(keep):
                a = molecules[i]; sim = float(ss[i]); diff = float(dd[i]); aci = float(ai[i])
                obs = bool(events[i, j])
                row = dict(pair_id='S%d_%d_%d' % (seed, a['molecule_id'], b['molecule_id']), seed=seed,
                           molecule_id_a=a['molecule_id'], molecule_id_b=b['molecule_id'],
                           smiles_a=a['smiles'], smiles_b=b['smiles'], vina_a=a['vina'], vina_b=b['vina'],
                           tanimoto=sim, abs_delta_vina=diff, ACI=aci, improvement_a_to_b=a['vina']-b['vina'],
                           step_a=a['step'], step_b=b['step'], vina_calls_a=a['vina_calls'], vina_calls_b=b['vina_calls'],
                           eligible_a=a['eligible'], eligible_b=b['eligible'], observed_online=obs,
                           online_event_count=int(events[i,j]), first_online_step=int(first_step[i,j]) if obs else '',
                           first_online_vina_calls=int(first_call[i,j]) if obs else '')
                w.writerow(row)
                counts['posthoc_code_pairs'] += 1
                if obs:
                    counts['observed_recovered'] += 1
                    for t in online_calls:
                        if sim >= t: online_calls[t].append(int(first_call[i,j]))
                if sim >= .5: high_pairs.append(row)
    assert counts['observed_recovered'] == observed
    assert int(bins.sum()) == n*(n-1)//2
    histograms[str(seed)] = bins
    summary = dict(seed=seed, successful_visits=len(records), unique_molecules=n,
                   all_unordered_pairs=n*(n-1)//2, logged_pair_events=logged_events,
                   first_visit_logged_events=first_visit_events, online_unique_pairs=observed,
                   repeated_pair_events=logged_events-observed,
                   posthoc_code_pairs=counts['posthoc_code_pairs'],
                   online_sim_ge_05=threshold_counts[.5][1], posthoc_sim_ge_05=threshold_counts[.5][0],
                   online_sim_ge_07=threshold_counts[.7][1], posthoc_sim_ge_07=threshold_counts[.7][0],
                   fingerprint_identical_pairs=counts['fingerprint_identical_pairs'], max_abs_delta_vina=max_diff)
    summaries.append(summary)
    for t, (posthoc, online) in threshold_counts.items():
        thresholds.append(dict(seed=seed, min_tanimoto=t, online_unique_pairs=online, posthoc_code_pairs=posthoc))
    for call in range(0, 2001, 25):
        trajectories.append(dict(seed=seed, vina_calls=call,
                                 **{'online_sim_ge_'+str(t):sum(x<=call for x in v) for t,v in online_calls.items()}))
    validations.append(dict(seed=seed, detector_source_hash_matches=True, chemistry_source_hash_matches=True,
                            max_logged_similarity_error=err_sim, max_logged_aci_error=err_aci,
                            max_logged_delta_error=err_delta, all_online_pairs_recovered=True,
                            histogram_covers_all_pairs=True, canonical_collapses=len(canonical_map)-n))
    print(json.dumps(summary), flush=True)
    del records, similarities, events, first_step, first_call

if not DEPICT_ONLY:
    high_pairs.sort(key=lambda r: (-r['tanimoto'], -r['abs_delta_vina'], r['seed'], r['molecule_id_a'], r['molecule_id_b']))
    online_high = [r for r in high_pairs if r['observed_online']]
    write_csv(DATA/'posthoc_similarity_ge_0p5.csv', high_pairs, FIELDS)
    write_csv(DATA/'online_similarity_ge_0p5.csv', online_high, FIELDS)
    write_csv(DATA/'posthoc_similarity_ge_0p7.csv', [r for r in high_pairs if r['tanimoto']>=.7], FIELDS)
    write_csv(DATA/'online_similarity_ge_0p7.csv', [r for r in online_high if r['tanimoto']>=.7], FIELDS)
    write_csv(DATA/'summary_by_seed.csv', summaries)
    write_csv(DATA/'similarity_thresholds.csv', thresholds)
    write_csv(DATA/'online_trajectories.csv', trajectories)
    write_csv(DATA/'molecule_catalog.csv', all_molecules)
    np.savez_compressed(str(DATA/'landscape_histograms.npz'), similarity_edges=sx, difference_edges=dy, **histograms)
    write_json(DATA/'validation.json', validations)
    write_json(DATA/'source_sha256.json', source_hashes)
    write_json(DATA/'environment.json', dict(python=platform.python_version(), rdkit=rdkit.__version__, numpy=np.__version__,
                                           fingerprint='Morgan radius=2, 2048 bits, useChirality=False',
                                           detector_source_sha256=source_hash, chemistry_source_sha256=chem_hash,
                                           analysis='within-seed, first-successful canonical molecules, unordered pairs'))
    # Deterministic, disclosed examples: highest similarity observed pair per seed.
    examples = [next(r for r in online_high if r['seed']==seed) for seed in SEEDS]
    write_json(DATA/'selected_examples.json', examples)
else:
    import pandas as pd
    high_pairs = pd.read_csv(DATA/'posthoc_similarity_ge_0p5.csv').to_dict('records')
    online_high = [r for r in high_pairs if r['observed_online']]

# RDKit generates the structures from recorded SMILES. Atom labels use Times New Roman outlines.
depiction_meta = []
sdf_file = (STRUCT/'all_similarity_ge_0p5_paired_molecules.sdf').open('w', encoding='utf-8')
sdf = Chem.SDWriter(sdf_file)
for row in high_pairs:
    mols = [Chem.MolFromSmiles(row['smiles_'+tag]) for tag in ['a','b']]
    result = rdFMCS.FindMCS(mols, timeout=5, ringMatchesRingOnly=True, completeRingsOnly=True,
                           atomCompare=rdFMCS.AtomCompare.CompareElements,
                           bondCompare=rdFMCS.BondCompare.CompareOrderExact, matchValences=True)
    core = Chem.MolFromSmarts(result.smartsString) if result.numAtoms else None
    for m in mols: rdDepictor.Compute2DCoords(m)
    alignment = False
    if core is not None:
        # Rotate intact RDKit layouts, without constraining local bond geometry.
        # This avoids crowded heteroatom labels and preserves E/Z configurations.
        matches = [m.GetSubstructMatch(core) for m in mols]
        if len(matches[0]) >= 2 and len(matches[0]) == len(matches[1]):
            xyz = [np.array(m.GetConformer().GetPositions())[:, :2] for m in mols]
            ref = xyz[0][list(matches[0])]; moving = xyz[1][list(matches[1])]
            ref = ref - ref.mean(axis=0); moving = moving - moving.mean(axis=0)
            u, singular, vt = np.linalg.svd(moving.T.dot(ref))
            rotation = u.dot(vt)
            if np.linalg.det(rotation) < 0:
                u[:, -1] *= -1; rotation = u.dot(vt)
            rotated = (xyz[1] - xyz[1].mean(axis=0)).dot(rotation)
            conf = mols[1].GetConformer()
            for atom_i, (x, y) in enumerate(rotated):
                conf.SetAtomPosition(atom_i, (float(x), float(y), 0.))
            alignment = True
    # Only keep an orientation if its serialized 2D stereochemistry is unchanged.
    if alignment:
        for m in mols:
            rt = Chem.MolFromMolBlock(Chem.MolToMolBlock(m))
            if rt is None or Chem.MolToSmiles(rt) != Chem.MolToSmiles(m):
                alignment = False
                break
    if not alignment:
        for m in mols: rdDepictor.Compute2DCoords(m)
    for m in mols:
        rt = Chem.MolFromMolBlock(Chem.MolToMolBlock(m))
        assert rt is not None and Chem.MolToSmiles(rt) == Chem.MolToSmiles(m)
    for tag, mol in zip(['a','b'], mols):
        match = set(mol.GetSubstructMatch(core)) if core is not None else set()
        changed = [i for i in range(mol.GetNumAtoms()) if i not in match]
        drawer = rdMolDraw2D.MolDraw2DSVG(420, 200)
        opts = drawer.drawOptions()
        opts.fontFile = 'C:/Windows/Fonts/times.ttf'
        opts.useBWAtomPalette(); opts.minFontSize=14; opts.maxFontSize=18
        opts.bondLineWidth = 2
        drawer.DrawMolecule(mol, highlightAtoms=changed, highlightBonds=[],
                            highlightAtomColors={i:(.89,.78,.62) for i in changed})
        drawer.FinishDrawing()
        text = drawer.GetDrawingText()
        (STRUCT/(row['pair_id']+'_'+tag+'.svg')).write_text(text,encoding='utf-8')
        mol.SetProp('_Name', row['pair_id']+'_'+tag.upper())
        for key in ['pair_id','seed','tanimoto','abs_delta_vina','ACI','observed_online']:
            mol.SetProp(key,str(row[key]))
        mol.SetProp('pair_member',tag.upper()); mol.SetProp('source_smiles',row['smiles_'+tag])
        mol.SetProp('source_molecule_id',str(row['molecule_id_'+tag])); mol.SetProp('raw_vina_kcal_mol',str(row['vina_'+tag]))
        sdf.write(mol)
    depiction_meta.append(dict(pair_id=row['pair_id'], mcs_atoms=result.numAtoms, mcs_timed_out=result.canceled,
                               rigid_rotation_to_common_core=alignment, atom_label_font='C:/Windows/Fonts/times.ttf'))
sdf.close()
sdf_file.close()
write_json(DATA/'depiction_metadata.json',depiction_meta)
print('High-similarity pairs: online=%d, all posthoc=%d' % (len(online_high),len(high_pairs)),flush=True)
