"""Chemical definitions shared by generation and postprocessing. No new packages."""
import math


def canonicalize(smiles):
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    # Preserve stereochemistry, charges, salts and tautomers; do not silently
    # introduce a new standardization/protonation protocol.
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def fingerprint(smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return None if mol is None else AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def similarity(a, b):
    from rdkit import DataStructs
    return float(DataStructs.TanimotoSimilarity(a, b))


def properties(smiles, tox_model=None):
    import numpy as np
    import networkx as nx
    from rdkit import Chem
    from rdkit.Chem import QED, AllChem, rdmolops
    from . import sascorer
    canonical = canonicalize(smiles)
    if canonical is None:
        raise ValueError('Invalid SMILES')
    mol = Chem.MolFromSmiles(canonical)
    cycles = nx.cycle_basis(nx.Graph(rdmolops.GetAdjacencyMatrix(mol)))
    result = dict(smiles=canonical, qed=float(QED.qed(mol)),
                  sa=float(sascorer.calculateScore(mol)),
                  max_ring_size=max([len(r) for r in cycles] or [0]), toxicity=None)
    if tox_model is not None:
        # Preserve the original eToxPred features (explicit H, 1024 bits).
        fp = AllChem.GetMorganFingerprintAsBitVect(Chem.AddHs(mol), 2, nBits=1024)
        x = np.array(list(fp.ToBitString()), dtype=float).reshape((1, 1024))
        result['toxicity'] = float(tox_model.predict_proba(x)[0, 1])
    for key in ('qed', 'sa', 'toxicity'):
        if result[key] is not None and not math.isfinite(result[key]):
            raise ValueError('Non-finite property: ' + key)
    if not 0 <= result['qed'] <= 1 or not 1 <= result['sa'] <= 10:
        raise ValueError('QED or official SA outside its defined range')
    if result['toxicity'] is not None and not 0 <= result['toxicity'] <= 1:
        raise ValueError('Toxicity probability outside [0,1]')
    return result


def final_eligible(record, config):
    if record.get('status') != 'ok' or not record.get('raw_docking'):
        return False
    from .dual_protocol import dual_scores
    try:
        dual_scores(record)
    except (TypeError, ValueError):
        return False
    if any(not math.isfinite(float(d)) for d in record['raw_docking']):
        return False
    if not math.isfinite(float(record['sa'])) or record['sa'] > config.get('saThreshold', 6):
        return False
    if record['max_ring_size'] > config.get('max_ring_size', 8):
        return False
    if config.get('isUseeToxPred', True):
        tox = record.get('toxicity')
        if tox is None or not math.isfinite(float(tox)) or tox >= config.get('toxThreshold', 0.7):
            return False
    return True
