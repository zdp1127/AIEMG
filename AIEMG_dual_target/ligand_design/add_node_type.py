"""Generator policy and one shared molecule evaluation context."""
import math
import numpy as np
try:
    from .chemistry import canonicalize, properties
except ImportError:
    from chemistry import canonicalize, properties


class ModelPolicy:
    def __init__(self, model, tokens, maxlen=82, seed=42):
        self.model, self.tokens, self.maxlen = model, list(tokens), int(maxlen)
        self.rng = np.random.RandomState(seed)  # Compatible with original numpy.
        if self.tokens[:2] != ['\n', '&']:
            raise ValueError('Unexpected BOS/EOS IDs')

    def probabilities(self, prefix):
        if not prefix or len(prefix) > self.maxlen:
            raise ValueError('Invalid model prefix length')
        x = np.zeros((1, self.maxlen), dtype=np.int32)
        x[0, :len(prefix)] = prefix
        predictions = self.model.predict_on_batch(x)
        probs = np.asarray(predictions[0, len(prefix) - 1], dtype=np.float64).copy()
        if probs.shape != (len(self.tokens),) or not np.all(np.isfinite(probs)) or np.any(probs < 0):
            raise ValueError('Invalid model probabilities')
        probs[1] = 0.0  # BOS cannot occur inside a SMILES.
        total = probs.sum()
        if total <= 0:
            raise ValueError('Model has no allowable next token')
        return probs / total

    def expand(self, prefix, samples=30):
        if prefix[-1] == 0 or len(prefix) >= self.maxlen:
            return []
        probs = self.probabilities(prefix)
        actions = list(dict.fromkeys(int(i) for i in self.rng.choice(len(probs), size=samples, p=probs)))
        self.rng.shuffle(actions)
        return actions

    def rollout(self, prefix):
        sequence = list(prefix)
        while sequence[-1] != 0 and len(sequence) < self.maxlen:
            probs = self.probabilities(sequence)
            sequence.append(int(self.rng.choice(len(probs), p=probs)))
        if sequence[-1] != 0:
            return None  # Length-limited samples are explicitly incomplete.
        return ''.join(self.tokens[i] for i in sequence[1:-1])


def predict_smile(sequences, tokens):
    # Never drop the last chemical token on a length-limit termination.
    return [[tokens[i] for i in seq[1:-1]] if seq and seq[0] == 1 and seq[-1] == 0 else None
            for seq in sequences]


def make_input_smile(sequences):
    return [''.join(seq) if seq is not None else None for seq in sequences]


class MoleculeEvaluator:
    def __init__(self, config, docking_runner, tox_model=None, property_fn=None, canonical_fn=None):
        self.config, self.runner, self.tox_model = config, docking_runner, tox_model
        self.property_fn, self.canonical_fn = property_fn or properties, canonical_fn or canonicalize
        self.cache = {}

    def evaluate(self, smiles, molecule_id, deadline=None):
        if smiles is None:
            return dict(status='incomplete_sequence', input_smiles=None)
        canonical = self.canonical_fn(smiles)
        if canonical is None:
            return dict(status='invalid_smiles', input_smiles=smiles)
        if canonical in self.cache:
            # Raw scores are reused; history-dependent rewards are calculated
            # again against the current pre-update references.
            return dict(self.cache[canonical], cached=True, docking_calls=0)
        try:
            record = self.property_fn(canonical, self.tox_model)
        except (ValueError, RuntimeError) as exc:
            return dict(status='property_error', smiles=canonical, error=str(exc))
        if record['max_ring_size'] > self.config.get('max_ring_size', 8):
            return dict(record, status='ring_filtered')
        if self.config.get('isUseeToxPred', True):
            tox = record.get('toxicity')
            if tox is None or not math.isfinite(tox):
                raise ValueError('Toxicity filtering enabled without valid eToxPred output')
            if tox >= self.config.get('toxThreshold', 0.7):
                return dict(record, status='toxicity_filtered')
        # SA is an optimization objective here; final SA <= threshold filtering
        # is executed separately for reporting/top-K candidates.
        result = dict(record, **self.runner.evaluate(canonical, molecule_id, deadline))
        result['cached'] = False
        result['source_molecule_id'] = molecule_id
        if result['status'] == 'ok':
            self.cache[canonical] = dict(result)
        return result


class DualMoleculeEvaluator(MoleculeEvaluator):
    """Cache full successes; cap retries while the runner retains partial successes."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.failed_attempts = {}
        self.last_failures = {}

    def evaluate(self, smiles, molecule_id, deadline=None):
        canonical = self.canonical_fn(smiles) if smiles is not None else None
        cap = self.config.get('max_evaluation_attempts_per_molecule', 2)
        if canonical is not None and self.failed_attempts.get(canonical, 0) >= cap:
            result = dict(self.last_failures[canonical], status='retry_exhausted', retryable=False,
                          docking_calls=0, docking_calls_by_target={'EGFR': 0, 'HER2': 0})
            result['target_results'] = {name: dict(value, cached=True, docking_calls=0)
                for name, value in result.get('target_results', {}).items()}
            return result
        record = super().evaluate(smiles, molecule_id, deadline)
        permanent = ('incomplete_sequence', 'invalid_smiles', 'property_error',
                     'ring_filtered', 'toxicity_filtered', 'budget_exhausted', 'target_budget_exhausted')
        if record['status'] == 'ok':
            record['retryable'] = False
            if record.get('cached'):
                record['docking_calls_by_target'] = {'EGFR': 0, 'HER2': 0}
                record['target_results'] = {name: dict(value, cached=True, docking_calls=0)
                    for name, value in record.get('target_results', {}).items()}
        elif canonical is not None:
            count = self.failed_attempts.get(canonical, 0) + 1
            if record['status'] in permanent:
                count = cap
            self.failed_attempts[canonical] = count
            record.update(retryable=count < cap, evaluation_attempts=count)
            self.last_failures[canonical] = dict(record)
        else:
            record['retryable'] = False
        return record


def check_node_type(new_compound, dataDir=None, evaluator=None, deadline=None, first_id=1):
    """Batch API returning [raw_EGFR, raw_HER2, QED, None, SA, None].

    IER and ACS must subsequently be computed by the run-scoped ScoringContext.
    """
    if evaluator is None:
        raise ValueError('Pass the run-scoped MoleculeEvaluator; per-batch docking budgets are prohibited')
    indices, scores, valid = [], [], []
    started = evaluator.runner.budget.started
    for offset, smiles in enumerate(new_compound):
        if evaluator.runner.budget.remaining <= 0:
            break
        record = evaluator.evaluate(smiles, first_id + offset, deadline)
        if record['status'] == 'ok':
            from .dual_protocol import dual_scores
            energies = dual_scores(record)
            indices.append(offset)
            scores.append(energies + [record['qed'], None, record['sa'], None])
            valid.append(record['smiles'])
    return indices, scores, valid, evaluator.runner.budget.started - started

