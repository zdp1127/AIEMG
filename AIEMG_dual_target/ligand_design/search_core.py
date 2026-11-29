"""Pure search arithmetic: maximization, scalar marginal HV reward and UCT."""
import math


def objective_vector(values):
    values = tuple(float(x) for x in values)
    if not values or any(not math.isfinite(x) or x < 0 or x > 1 for x in values):
        raise ValueError('Objectives must be finite and in [0, 1]')
    return values


def dominates(a, b):
    if len(a) != len(b):
        raise ValueError('Different objective dimensions')
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def hypervolume(front):
    if not front:
        return 0.0
    from pygmo import hypervolume as hv
    points = [objective_vector(p) for p in front]
    # All objectives are positive-oriented. No clipping of negative raw IER here:
    # the explicit affine IER transform is applied before constructing objectives.
    return float(hv([[-x for x in p] for p in points]).compute([0.0] * len(points[0])))


def reference_hypervolume(front):
    """Exact box-union reference for small tests; production uses pinned pygmo."""
    points = list(set(objective_vector(p) for p in front))
    if not points:
        return 0.0
    if any(len(p) != len(points[0]) for p in points):
        raise ValueError('Different objective dimensions')
    def volume(rows):
        if not rows:
            return 0.0
        if len(rows[0]) == 1:
            return max(p[0] for p in rows)
        last, total = 0.0, 0.0
        for edge in sorted(set(p[0] for p in rows)):
            total += (edge - last) * volume([p[1:] for p in rows if p[0] >= edge])
            last = edge
        return total
    return volume(points)


def sa_objective(raw, mode='native'):
    raw = float(raw)
    if not math.isfinite(raw) or not 1 <= raw <= 10:
        raise ValueError('SA must lie in [1, 10]')
    if mode == 'unit_interval':
        return (10.0-raw)/9.0
    if mode == 'native':
        return 1.0-raw/10.0
    raise ValueError('Unknown SA normalization: '+mode)


def docking_objective(raw, mode='normal'):
    raw = float(raw)
    if not math.isfinite(raw):
        raise ValueError('Non-finite raw docking')
    if mode == 'linear':
        return max(0.0, min(1.0, -raw / 15.0))
    if mode != 'normal':
        raise ValueError('Unknown docking normalization: ' + mode)
    value = -0.1 * raw / (1.0 + abs(0.1 * raw))
    return 1.0 / (1.0 + math.exp(-value))


class ParetoArchive:
    def __init__(self, hv_function=None):
        self.records = []
        self.hv_function = hv_function or hypervolume
        self._hv = 0.0

    @property
    def front(self):
        return [list(r['objectives']) for r in self.records]

    @property
    def compounds(self):
        return [r['smiles'] for r in self.records]

    def Dominated(self, vector):
        vector = objective_vector(vector)
        return any(dominates(r['objectives'], vector) for r in self.records)

    def offer(self, record):
        point = objective_vector(record['objectives'])
        if self.records and len(point) != len(self.records[0]['objectives']):
            raise ValueError('Cannot change objective dimensions within a run')
        if record['smiles'] in self.compounds or self.Dominated(point):
            return False, 0.0
        # Equal vectors of distinct compounds may remain in the chemical archive;
        # their marginal HV reward is zero.
        kept = [r for r in self.records if not dominates(point, r['objectives'])]
        item = dict(record, objectives=list(point))
        new_hv = self.hv_function([r['objectives'] for r in kept] + [point])
        reward = max(0.0, new_hv - self._hv)
        self.records = kept + [item]
        self._hv = new_hv
        return True, reward

    def hv(self):
        return self._hv


class Node:
    def __init__(self, tokens=None, parent=None):
        self.tokens = list(tokens) if tokens is not None else [1]
        self.parent = parent
        self.children = []
        self.untried = None
        self.visits = 0
        self.reward_sum = 0.0
        self.closed = False

    @property
    def mean_reward(self):
        return self.reward_sum / self.visits if self.visits else 0.0

    def uct(self, exploration=1.2, visit_penalty=0.01):
        if self.visits == 0:
            return float('inf')
        n = max(1, self.parent.visits if self.parent else self.visits)
        return self.mean_reward + exploration * math.sqrt(2.0 * math.log(n) / self.visits) - visit_penalty * math.sqrt(self.visits)

    def Update(self, reward):
        reward = float(reward)
        if not math.isfinite(reward):
            raise ValueError('Backpropagation requires a finite scalar reward')
        self.visits += 1
        self.reward_sum += reward

    def backpropagate(self, reward):
        node = self
        while node is not None:
            node.Update(reward)
            node = node.parent

    def to_dict(self):
        return dict(tokens=self.tokens, visits=self.visits, reward_sum=self.reward_sum,
                    untried=self.untried, closed=self.closed,
                    children=[c.to_dict() for c in self.children])

    @classmethod
    def from_dict(cls, state, parent=None):
        node = cls(state['tokens'], parent)
        node.visits, node.reward_sum = state['visits'], state['reward_sum']
        node.untried = state['untried']
        node.closed = state.get('closed', False)
        node.children = [cls.from_dict(c, node) for c in state['children']]
        return node
