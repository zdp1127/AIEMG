"""Raw-docking cliff memory. Threshold units: kcal/mol, never normalized scores."""
import math
try:
    from .chemistry import canonicalize, fingerprint, similarity
except ImportError:
    from chemistry import canonicalize, fingerprint, similarity


class ActivityCliffDetector:
    def __init__(self, alpha1=0.5, alpha2=2.0, max_memory_size=1000,
                 canonical_fn=None, fingerprint_fn=None, similarity_fn=None):
        if not math.isfinite(alpha1) or alpha1 <= 0 or not math.isfinite(alpha2) or alpha2 < 0:
            raise ValueError('Cliff thresholds must be finite, alpha1 > 0, alpha2 >= 0')
        if not isinstance(max_memory_size, int) or max_memory_size < 1:
            raise ValueError('max_memory_size must be a positive integer')
        self.alpha1, self.alpha2, self.max_memory_size = alpha1, alpha2, max_memory_size
        self.canonical = canonical_fn or canonicalize
        self.fingerprint = fingerprint_fn or fingerprint
        self.similarity = similarity_fn or similarity
        self.memory = {}
        self.pair_count = 0

    def detect(self, smiles, raw_docking):
        raw = float(raw_docking)
        if not math.isfinite(raw):
            raise ValueError('Non-finite RAW docking')
        smi = self.canonical(smiles)
        fp = self.fingerprint(smi) if smi else None
        if fp is None:
            return []
        pairs = []
        for other, entry in self.memory.items():
            if other == smi:
                continue
            difference = abs(raw - entry['raw_docking'])
            # Inclusive 0.5 boundary; tolerance only accounts for binary roundoff.
            if difference < self.alpha1 and not math.isclose(difference, self.alpha1, rel_tol=0, abs_tol=1e-12):
                continue
            sim = self.similarity(fp, entry['fp'])
            if not math.isfinite(sim) or not 0 < sim < 1:
                # Fingerprint identity is not proof of molecular identity; it is
                # excluded here because the ACI denominator would be zero.
                continue
            aci = difference / (1.0 - sim)
            if aci <= self.alpha2:
                continue
            delta = entry['raw_docking'] - raw  # Positive when new docking improves.
            pairs.append(dict(smiles1=other, smiles2=smi, raw_docking1=entry['raw_docking'],
                              raw_docking2=raw, similarity=sim, dist=1 - sim, ACI=aci,
                              delta=delta, raw_acr=delta / self.alpha1,
                              clipped_acr=max(-1.0, min(1.0, delta / self.alpha1))))
        return pairs

    @staticmethod
    def acr(pairs):
        if not pairs:
            return 0.0
        return max(-1.0, min(1.0, sum(p['raw_acr'] for p in pairs) / len(pairs)))

    def update(self, smiles, raw_docking):
        raw = float(raw_docking)
        if not math.isfinite(raw):
            raise ValueError('Non-finite RAW docking')
        smi = self.canonical(smiles)
        if not smi or smi in self.memory:
            return
        fp = self.fingerprint(smi)
        if fp is None:
            return
        self.memory[smi] = dict(raw_docking=raw, fp=fp)
        best = sorted(self.memory, key=lambda s: (self.memory[s]['raw_docking'], s))[:self.max_memory_size]
        self.memory = {s: self.memory[s] for s in best}

    def detect_activity_cliffs(self, new_smiles, raw_docking):
        # Deliberately scalar-only: passing an objective vector raises TypeError.
        if len(new_smiles) != len(raw_docking):
            raise ValueError('Mismatched smiles/raw docking lengths')
        return [p for s, raw in zip(new_smiles, raw_docking) for p in self.detect(s, raw)]

    def update_memory(self, new_smiles, raw_docking):
        if len(new_smiles) != len(raw_docking):
            raise ValueError('Mismatched smiles/raw docking lengths')
        for s, raw in zip(new_smiles, raw_docking):
            self.update(s, raw)

    def to_dict(self):
        return dict(parameters=dict(alpha1=self.alpha1, alpha2=self.alpha2, max_memory_size=self.max_memory_size),
                    memory=[dict(smiles=s, raw_docking=r['raw_docking']) for s, r in self.memory.items()],
                    pair_count=self.pair_count)

    @classmethod
    def from_dict(cls, state, **backends):
        result = cls(**dict(state['parameters'], **backends))
        for r in state['memory']:
            result.update(r['smiles'], r['raw_docking'])
        result.pair_count = state.get('pair_count', 0)
        return result

