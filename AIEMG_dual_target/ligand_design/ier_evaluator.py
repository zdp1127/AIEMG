"""IER with aligned bounded fingerprints and a separate ordered full visit history."""
from collections import deque
import json
import math
try:
    from .chemistry import fingerprint, similarity
except ImportError:
    from chemistry import fingerprint, similarity


class IEREvaluator:
    def __init__(self, pareto_pool=None, history_pool=None, alpha=0.5, gamma=0.3,
                 k_neighbors=5, h_max=1000, tau_rep=0.85,
                 fingerprint_fn=None, similarity_fn=None):
        self.fingerprint = fingerprint_fn or fingerprint
        self.similarity = similarity_fn or similarity
        self.alpha, self.gamma = alpha, gamma
        self.k_neighbors, self.h_max, self.tau_rep = k_neighbors, h_max, tau_rep
        self._validate()
        self.pareto_pool, self.history_pool = [], []
        self._history_smiles_deque = deque(maxlen=h_max)
        self.active_history_fps = deque(maxlen=h_max)
        self.pareto_fps = []
        self._stats = dict(attempted_evaluations=0, valid_evaluations=0, moments={})
        self.update_pools(pareto_pool or [], history_pool or [])

    def _validate(self):
        if not math.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
            raise ValueError('IER alpha must be in [0,1]')
        if not math.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError('IER gamma must be finite and nonnegative')
        if not math.isfinite(self.tau_rep) or not 0 <= self.tau_rep <= 1:
            raise ValueError('tau_rep must be in [0,1]')
        if any(not isinstance(n, int) or n < 1 for n in (self.k_neighbors, self.h_max)):
            raise ValueError('k_neighbors and h_max must be positive integers')

    def _rebuild_history(self):
        tail = self.history_pool[-self.h_max:]
        self._history_smiles_deque = deque(tail, maxlen=self.h_max)
        self.active_history_fps = deque((self.fingerprint(s) for s in tail), maxlen=self.h_max)

    def calculate_ier_components(self, target_smiles):
        self._stats['attempted_evaluations'] += 1
        fp = self.fingerprint(target_smiles)
        if fp is None:
            return dict(valid=False, Nov_P=None, Nov_H=None, Rep=None, IER=None)
        sims_p = [self.similarity(fp, other) for other in self.pareto_fps if other is not None]
        sims_h = sorted([self.similarity(fp, other) for other in self.active_history_fps if other is not None], reverse=True)
        nearest = sims_h[:self.k_neighbors]
        nov_p = 1.0 - max(sims_p) if sims_p else 1.0
        nov_h = 1.0 - sum(nearest) / len(nearest) if nearest else 1.0
        rep = sum(s >= self.tau_rep for s in nearest) / len(nearest) if nearest else 0.0
        ier = self.alpha * nov_p + (1 - self.alpha) * nov_h - self.gamma * rep
        result = dict(valid=True, Nov_P=nov_p, Nov_H=nov_h, Rep=rep, IER=ier)
        if any(not math.isfinite(result[k]) for k in ('Nov_P', 'Nov_H', 'Rep', 'IER')):
            raise ValueError('Non-finite IER component')
        self._stats['valid_evaluations'] += 1
        n = self._stats['valid_evaluations']
        for key in ('Nov_P', 'Nov_H', 'Rep', 'IER'):
            mean, m2 = self._stats['moments'].get(key, [0.0, 0.0])
            delta = result[key] - mean
            mean += delta / n
            m2 += delta * (result[key] - mean)
            self._stats['moments'][key] = [mean, m2]
        return result

    def calculate_ier(self, target_smiles):
        return self.calculate_ier_components(target_smiles)['IER']

    def update_pools(self, pareto_pool=None, history_pool=None):
        if pareto_pool is not None:
            self.pareto_pool = list(pareto_pool)
            self.pareto_fps = [self.fingerprint(s) for s in self.pareto_pool]
        if history_pool is not None:
            self.history_pool = list(history_pool)
            self._rebuild_history()

    def add_to_history(self, smiles):
        fp = self.fingerprint(smiles)
        if fp is None:
            return False
        self.history_pool.append(smiles)  # Preserve repeats and evaluation order.
        self._history_smiles_deque.append(smiles)
        self.active_history_fps.append(fp)
        return True

    def get_active_history_memory(self):
        return list(self._history_smiles_deque)

    def get_pool_stats(self):
        n = self._stats['valid_evaluations']
        stats = {k: v for k, v in self._stats.items() if k != 'moments'}
        for key in ('Nov_P', 'Nov_H', 'Rep', 'IER'):
            mean, m2 = self._stats['moments'].get(key, [0.0, 0.0])
            stats[key + '_mean'] = mean if n else None
            stats[key + '_std'] = math.sqrt(max(0, m2) / (n - 1)) if n > 1 else None
        return dict(pareto_pool_size=len(self.pareto_pool), history_pool_size=len(self.history_pool),
                    active_history_size=len(self._history_smiles_deque), evaluation_stats=stats)

    def set_parameters(self, **parameters):
        old = {k: getattr(self, k) for k in ('alpha', 'gamma', 'k_neighbors', 'h_max', 'tau_rep')}
        try:
            for k, v in parameters.items():
                if k not in old:
                    raise ValueError('Unknown IER parameter: ' + k)
                if v is not None:
                    setattr(self, k, v)
            self._validate()
        except Exception:
            for k, v in old.items():
                setattr(self, k, v)
            raise
        self._rebuild_history()  # Grow from full history; never truncate full history.

    def to_dict(self):
        return dict(pareto_pool=list(self.pareto_pool), history_pool=list(self.history_pool),
                    active_history=self.get_active_history_memory(), stats=self._stats,
                    parameters={k: getattr(self, k) for k in ('alpha', 'gamma', 'k_neighbors', 'h_max', 'tau_rep')})

    @classmethod
    def from_dict(cls, state, **backends):
        obj = cls(pareto_pool=state['pareto_pool'], history_pool=state['history_pool'],
                  **dict(state['parameters'], **backends))
        if obj.get_active_history_memory() != state['active_history']:
            raise ValueError('Checkpoint active history does not match full-history suffix')
        obj._stats = state['stats']
        return obj

    def save_state(self, filepath):
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, allow_nan=False)

    @classmethod
    def load_state(cls, filepath):
        with open(filepath, encoding='utf-8') as f:
            return cls.from_dict(json.load(f))

