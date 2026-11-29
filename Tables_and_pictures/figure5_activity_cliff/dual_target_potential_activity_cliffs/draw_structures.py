from pathlib import Path
import json
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFMCS,rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
OUT=Path(__file__).resolve().parent;DATA=OUT/'data';STRUCT=OUT/'structures';STRUCT.mkdir(exist_ok=True)
RDLogger.DisableLog('rdApp.warning');RDLogger.DisableLog('rdApp.error')
high_pairs=pd.read_csv(DATA/'all_target_or_mean_similarity_ge_0p5.csv').to_dict('records')
online_high=[r for r in high_pairs if r['observed_online']]
def write_json(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')
# RDKit generates the structures from recorded SMILES. Atom labels use Times New Roman outlines.
depiction_meta = []
sdf_file = (STRUCT/'all_similarity_ge_0p5_paired_molecules.sdf').open('w', encoding='utf-8')
sdf = Chem.SDWriter(sdf_file)
primary_file=(STRUCT/'mean_cliff_similarity_ge_0p5_paired_molecules.sdf').open('w',encoding='utf-8')
primary_sdf=Chem.SDWriter(primary_file)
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
        for key in ['pair_id','seed','tanimoto','abs_delta_vina','ACI','observed_online','mean_cliff','egfr_cliff','her2_cliff','both_targets_cliff','direction','delta_egfr','delta_her2']:
            mol.SetProp(key,str(row[key]))
        mol.SetProp('pair_member',tag.upper()); mol.SetProp('source_smiles',row['smiles_'+tag])
        mol.SetProp('source_molecule_id',str(row['molecule_id_'+tag])); mol.SetProp('mean_vina_kcal_mol',str(row['vina_'+tag])); mol.SetProp('EGFR_vina_kcal_mol',str(row['egfr_'+tag])); mol.SetProp('HER2_vina_kcal_mol',str(row['her2_'+tag]))
        sdf.write(mol)
        if row['mean_cliff']: primary_sdf.write(mol)
    depiction_meta.append(dict(pair_id=row['pair_id'], mcs_atoms=result.numAtoms, mcs_timed_out=result.canceled,
                               rigid_rotation_to_common_core=alignment, atom_label_font='C:/Windows/Fonts/times.ttf'))
sdf.close()
primary_sdf.close(); primary_file.close()
sdf_file.close()
write_json(DATA/'depiction_metadata.json',depiction_meta)
print('High-similarity pairs: online=%d, all posthoc=%d' % (len(online_high),len(high_pairs)),flush=True)

with (STRUCT/'all_similarity_ge_0p5_paired_molecules.sdf').open('rb') as f:
    exported=list(Chem.ForwardSDMolSupplier(f))
assert len(exported)==2*len(high_pairs) and all(m is not None for m in exported)
assert all(Chem.MolToSmiles(m)==Chem.MolToSmiles(Chem.MolFromSmiles(m.GetProp('source_smiles'))) for m in exported)
write_json(DATA/'sdf_verification.json',dict(molecule_entries=len(exported),all_parse=True,source_isomeric_smiles_match=True))
