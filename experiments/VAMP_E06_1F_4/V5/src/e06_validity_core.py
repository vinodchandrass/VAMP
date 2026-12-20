"""Finite-state validity inference for E06.1F.2–3.

Adapted from E02.2 (transition/reset), E02.3A (joint risk) and
E02.3B (Bayesian model averaging). No experiment executes on import.

State bit 1 means invalid relative to the currently stored value.
Invalidity persists until an authoritative refresh. Groups are
conditionally independent given a fixed latent model hypothesis and
observed event history. This is not a general dependency-graph solver.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np


def probability(x):
    x = float(x)
    if not np.isfinite(x) or not 0.0 <= x <= 1.0:
        raise ValueError("Probability outside [0, 1]")
    return x


def transition(local, shared):
    """P(next | current): independent local changes OR a group shock.

    Each local rate may differ. Row/column indices are bit masks, with
    item zero the least significant bit. Shared shock invalidates all
    group items; local changes and the shock are independent.
    """
    local = tuple(probability(x) for x in local)
    shared = probability(shared)
    k = len(local)
    if not 1 <= k <= 8:
        raise ValueError("Exact groups must contain 1–8 items")
    size = 1 << k
    matrix = np.zeros((size, size))
    for state in range(size):
        for flags in product((0, 1), repeat=k):
            p = 1.0 - shared
            dest = state
            for i, flag in enumerate(flags):
                p *= local[i] if flag else 1.0 - local[i]
                if flag:
                    dest |= 1 << i
            matrix[state, dest] += p
        matrix[state, size - 1] += shared
    return matrix


@dataclass(frozen=True)
class HazardProfile:
    """One group's rates for one externally observable event class."""
    local: tuple
    shared: float

    def __post_init__(self):
        local = tuple(probability(x) for x in self.local)
        if not 1 <= len(local) <= 8:
            raise ValueError("Exact groups must contain 1–8 items")
        object.__setattr__(self, "local", local)
        object.__setattr__(self, "shared", probability(self.shared))


class ValidityFilter:
    """Exact group filtering, with finite Bayesian model uncertainty.

    hypotheses[h][g][event_class] is a HazardProfile. Every group needs
    an explicit 'default' profile; all hypotheses use identical group
    sizes and event-class sets. Event labels must be observed before
    prediction, never recovered from hidden simulator truth.

    Initial state: all items have independently confirmed values.
    No fitted rates or default policy thresholds are embedded.
    """

    def __init__(self, hypotheses, model_weights):
        self.hypotheses = tuple(
            tuple(dict(events) for events in model)
            for model in hypotheses
        )
        if not self.hypotheses or not self.hypotheses[0]:
            raise ValueError("At least one model and one group required")
        base = self.hypotheses[0]
        if any("default" not in events for events in base):
            raise ValueError("A default event profile is required")
        self.sizes = tuple(len(events["default"].local) for events in base)
        self.group_count = len(self.sizes)
        self.weights = np.array(model_weights, dtype=float, copy=True)
        if (self.weights.shape != (len(self.hypotheses),)
                or not np.all(np.isfinite(self.weights))
                or np.any(self.weights < 0)
                or not np.isclose(self.weights.sum(), 1.0)):
            raise ValueError("Invalid model weight vector")
        self.weights /= self.weights.sum()
        self._transitions = []
        self._states = tuple(
            ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1)
            for k in self.sizes
        )
        self._beliefs = []
        for model in self.hypotheses:
            if len(model) != self.group_count:
                raise ValueError("Inconsistent group count")
            matrices = []
            parts = []
            for g, events in enumerate(model):
                if set(events) != set(base[g]):
                    raise ValueError("Inconsistent event classes")
                if any(len(v.local) != self.sizes[g] for v in events.values()):
                    raise ValueError("Inconsistent group size")
                matrices.append({
                    label: transition(v.local, v.shared)
                    for label, v in events.items()
                })
                b = np.zeros(1 << self.sizes[g])
                b[0] = 1.0
                parts.append(b)
            self._transitions.append(matrices)
            self._beliefs.append(parts)

    def clone(self):
        """Copy mutable beliefs/weights; reuse read-only transition tables."""
        other = object.__new__(type(self))
        other.__dict__.update(self.__dict__)
        other.weights = self.weights.copy()
        other._beliefs = [[b.copy() for b in groups] for groups in self._beliefs]
        return other

    def _check_item(self, group, item):
        if not (0 <= group < self.group_count
                and 0 <= item < self.sizes[group]):
            raise IndexError("Unknown group/item")

    def predict(self, events=None):
        """One temporal transition, before observations at that step."""
        labels = ("default",) * self.group_count if events is None else tuple(events)
        if len(labels) != self.group_count:
            raise ValueError("One event label per group required")
        if any(label not in self.hypotheses[0][g] for g, label in enumerate(labels)):
            raise ValueError("Unknown event label")
        for h, groups in enumerate(self._beliefs):
            for g, label in enumerate(labels):
                groups[g] = groups[g] @ self._transitions[h][g][label]

    def marginals(self):
        """Mixture invalidity probabilities indexed by (group, local item)."""
        return {
            (g, i): float(np.clip(sum(
                w * (self._beliefs[h][g] @ self._states[g][:, i])
                for h, w in enumerate(self.weights)
            ), 0.0, 1.0))
            for g, k in enumerate(self.sizes)
            for i in range(k)
        }

    def model_variance(self):
        """Between-hypothesis variance of marginal invalidity (not total variance)."""
        mean = self.marginals()
        return {
            (g, i): float(sum(
                w * (self._beliefs[h][g] @ self._states[g][:, i] - mean[g, i])**2
                for h, w in enumerate(self.weights)
            ))
            for g, k in enumerate(self.sizes)
            for i in range(k)
        }

    def observe(self, group, item, outcome, sensitivity=1.0, specificity=1.0):
        """Condition on verifier outcome (1=invalid, 0=valid), without refresh.

        Returns predictive evidence probability. Zero-probability observed
        evidence is a model failure, not an implicit fallback. An individual
        impossible hypothesis receives zero weight; the other models survive.
        """
        self._check_item(group, item)
        if outcome not in (0, 1):
            raise ValueError("Binary observation required")
        sensitivity, specificity = probability(sensitivity), probability(specificity)
        invalid = self._states[group][:, item]
        positive = np.where(invalid, sensitivity, 1-specificity)
        likelihood = positive if outcome == 1 else 1-positive
        unnormalised = [b[group] * likelihood for b in self._beliefs]
        evidence = np.array([b.sum() for b in unnormalised])
        weighted = self.weights * evidence
        total = float(weighted.sum())
        if total <= 0.0:
            raise ValueError("Observation impossible under all active hypotheses")
        for h, e in enumerate(evidence):
            if e > 0:
                self._beliefs[h][group] = unnormalised[h] / e
        self.weights = weighted / total
        return total

    def authoritative_lookup(self, group, item, changed):
        """Observe exact changed/not-changed, then refresh that item only.

        Caller must have obtained the current value from an authoritative
        source and must store that value alongside this belief update.
        Ordinary noisy observations must use observe(), not this method.
        """
        evidence = self.observe(group, item, changed)
        states = np.arange(1 << self.sizes[group])
        reset = states & ~(1 << item)
        for h in range(len(self.weights)):
            if self.weights[h] > 0:
                self._beliefs[h][group] = np.bincount(
                    reset, weights=self._beliefs[h][group],
                    minlength=len(states)
                )
        return evidence


def terminal_action(p_invalid, wrong_cost, abstention_cost):
    """Restricted exact-value terminal decision; ties favour reuse."""
    p_invalid = probability(p_invalid)
    wrong_cost, abstention_cost = float(wrong_cost), float(abstention_cost)
    if not all(np.isfinite(x) and x >= 0 for x in (wrong_cost, abstention_cost)):
        raise ValueError("Costs must be finite and nonnegative")
    return "REUSE" if p_invalid * wrong_cost <= abstention_cost else "ABSTAIN"


def risk(filter_, task_costs):
    """Current Bayes risk for additive exact-value losses.

    task_costs maps (group, item) to (wrong_cost, abstention_cost).
    """
    p = filter_.marginals()
    total = 0.0
    for item, (wrong, abstain) in task_costs.items():
        terminal_action(p[item], wrong, abstain)
        total += min(p[item]*wrong, abstain)
    return total


def immediate_lookup_value(filter_, item, task_costs, cost=1.0):
    """Net one-step VOI for an exact authoritative lookup plus refresh.

    Includes spillover to other task items via the posterior. No claim
    of long-horizon optimality; future refresh value is a later stage.
    """
    cost = float(cost)
    if not np.isfinite(cost) or cost < 0:
        raise ValueError("Invalid verification cost")
    p = filter_.marginals()[item]
    expected = 0.0
    for y, mass in ((0, 1-p), (1, p)):
        if mass > 0:
            branch = filter_.clone()
            branch.authoritative_lookup(*item, y)
            expected += mass * risk(branch, task_costs)
    return risk(filter_, task_costs) - expected - cost
