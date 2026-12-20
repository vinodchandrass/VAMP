"""Development-only calibration and budget-constrained registry planning.

No held-out generator or test execution entry point is provided.
Fitted transition rates use supervised simulator development labels:
local events and group shocks. That is a simulation capability, not
an assumption that real deployed agents observe latent changes.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

from e06_validity_core import HazardProfile, ValidityFilter, terminal_action

HORIZON, BUDGET, N = 24, 12, 6
COST, ABSTAIN = 1.0, 3.0
WRONG = np.array([5., 10., 20.])
EVENTS = ('default', 'quiet', 'alert')
TIE_TOL = 1e-10
MODES = ('hidden', 'signal')
COUNTS = {'development': 60, 'validation': 30}
SEED_NAMESPACE = 619043
# Six configurations for each tuned acquisition family, declared before run.
TTL_GRID = tuple((age, pace) for age, pace in product((3, 5, 7), (1, 2)))
SEQUENTIAL_GRID = tuple((depth, price) for depth, price in product((2, 4, 6), (.5, 1.5)))
IMMEDIATE_GRID = tuple((0, price) for price in (0., .5, 1.5))


@dataclass
class Scenario:
    partition: str
    rep: int
    regime: str
    initial: np.ndarray
    values: np.ndarray
    local: np.ndarray
    shocks: np.ndarray
    signals: np.ndarray
    targets: np.ndarray
    weights: np.ndarray


def generate(partition, rep):
    if partition not in COUNTS or not 0 <= rep < COUNTS[partition]:
        raise ValueError('Only registered development/validation scenarios')
    return generate_with_seed(partition, rep, [SEED_NAMESPACE, 1 if partition == 'development' else 2, rep])


def generate_with_seed(partition, rep, seed_components):
    # Separate streams for changes, imperfect signals and tasks.
    seq = np.random.SeedSequence(seed_components)
    r, s, q = [np.random.default_rng(x) for x in seq.spawn(3)]
    regime = ('stationary', 'abrupt', 'bursty')[rep % 3]
    base = np.array([[.025, .04, .055]] * 2)
    initial = r.integers(100, 999, size=N)
    current = initial.copy()
    local, shocks, values, signals, targets, weights = [], [], [], [], [], []
    for t in range(HORIZON):
        local_rate = base * (1.8 if regime == 'abrupt' and t >= 12 else 1.)
        group_rate = .045 if regime == 'stationary' else (
            .02 if t < 12 else .12) if regime == 'abrupt' else (
            .25 if t in (5, 6, 13, 14, 19, 20) else .015)
        local_event = r.random((2, 3)) < local_rate
        shock = r.random(2) < group_rate
        # No direct access to latent shock; sensitivity .80,
        # specificity .85 for the observed alert.
        alert = s.random(2) < np.where(shock, .80, .15)
        changed = (local_event | shock[:, None]).reshape(N)
        current = current + 1000 * changed
        values.append(current.copy())
        local.append(local_event)
        shocks.append(shock)
        signals.append(alert)
        targets.append(q.choice(N, 2, replace=False))
        weights.append(q.choice(WRONG, 2))
    return Scenario(partition, rep, regime, initial, np.array(values),
                    np.array(local), np.array(shocks), np.array(signals),
                    np.array(targets), np.array(weights))


def fit(development, hypotheses=5):
    """Supervised Beta(1,1) smoothing and finite posterior sampling.

    Full latent event labels are available solely in the simulator's
    development partition. Future forecast uses the unconditional
    default profile; event-conditioned profiles are based on noisy
    alerts, never the true shock label at execution.
    """
    ids = [x.rep for x in development]
    if (not development or any(x.partition != 'development' for x in development)
            or len(set(ids)) != len(ids) or hypotheses < 1):
        raise ValueError('Fit requires distinct development scenarios only')
    local = np.concatenate([x.local for x in development])
    shock = np.concatenate([x.shocks for x in development])
    signal = np.concatenate([x.signals for x in development])
    rng = np.random.default_rng(np.random.SeedSequence([SEED_NAMESPACE, 3]))
    params = []
    tasks = np.zeros((N, len(WRONG)))
    for x in development:
        for keys, weights in zip(x.targets, x.weights):
            for k, w in zip(keys, weights):
                tasks[k, int(np.flatnonzero(WRONG == w)[0])] += 1
    tasks /= len(development)*HORIZON
    # Each hypothesis is one draw from a smoothed conditional rate
    # model. Default shared rate is derived from the same draws and
    # empirical alert frequencies, avoiding independent contradictory
    # marginal/conditional estimates.
    for h in range(hypotheses):
        groups = []
        for g in range(2):
            def draw(k,n):
                return (k+1)/(n+2) if hypotheses == 1 else rng.beta(k+1,n-k+1)
            loc = tuple(float(draw(local[:,g,i].sum(),len(local))) for i in range(3))
            p_alert = float(draw(signal[:,g].sum(),len(signal)))
            g_rates = {}
            for label, mask in [('quiet', ~signal[:,g]), ('alert',signal[:,g])]:
                g_rates[label] = float(draw(shock[mask,g].sum(),mask.sum()))
            g_rates['default'] = (1-p_alert)*g_rates['quiet'] + p_alert*g_rates['alert']
            groups.append({label: HazardProfile(loc, g_rates[label]) for label in EVENTS})
        params.append(groups)
    return params, tasks


def independent(params):
    # Remove conditional shared-shock dependence while retaining the
    # same item marginal per model and event (BMA still shared).
    return [[{label: HazardProfile(tuple(1-(1-p)*(1-v.shared)
                    for p in v.local), 0.) for label,v in group.items()}
             for group in model] for model in params]


class PlannerFilter(ValidityFilter):
    """Vectorised prediction for projected no-further-check risk.

    Extends the tested finite-state filter, using its internal model
    conditional beliefs. Analytic forecast is checked against explicit
    transitions in unit tests. No additional observation is assumed.
    """
    def model_marginals(self):
        return np.array([
            np.concatenate([b @ st for b,st in zip(group,self._states)])
            for group in self._beliefs
        ])

    def marginals(self):
        p = np.clip(self.weights @ self.model_marginals(), 0,1)
        return {(g,i): float(p[3*g+i]) for g in range(2) for i in range(3)}

    def projected(self, depth):
        p = self.model_marginals()
        survival = np.array([
            [(1-v.local[i])*(1-v.shared)
             for group in model for v in [group['default']] for i in range(3)]
            for model in self.hypotheses
        ])
        # Future horizons 1..depth; model weights are current posterior.
        return np.clip(1-np.einsum('h,dhi->di', self.weights,
                      (1-p)[None,:,:]*survival[None,:,:]**np.arange(1,depth+1)[:,None,None]),0,1)


def vector(f):
    return np.clip(f.weights @ f.model_marginals(),0.,1.)


def objective(f, targets, weights, future_depth, task_rates):
    p = vector(f)
    value = float(np.minimum(p[targets]*weights, ABSTAIN).sum())
    if future_depth:
        # Expected sum of task risks under a no-future-check forecast,
        # with future task mix estimated from development. Future
        # alerts are not assumed observed in this approximation.
        pf = f.projected(future_depth)
        value += float((np.minimum(pf[:,:,None]*WRONG,ABSTAIN)*
                         task_rates[None,:,:]).sum())
    return value


def value_scores(f, candidates, targets, weights, depth, task_rates, remaining, time, price):
    if remaining <= 0:
        return {}
    depth = min(depth, HORIZON-1-time)
    base = objective(f, targets, weights, depth, task_rates)
    p = vector(f)
    # Heuristic shadow price of a scarce check. This is not a DP
    # multiplier or a proved optimum. Cost is charged once per lookup.
    opportunity = price * max(0., (HORIZON-time)/remaining - 1.)
    scores = {}
    for i in candidates:
        expected = 0.
        for y, prob in ((0,1-p[i]),(1,p[i])):
            if prob <= 0:
                continue
            branch = f.clone()
            branch.authoritative_lookup(i//3, i%3, y)
            expected += prob*objective(branch, targets, weights, depth, task_rates)
        scores[i] = base-expected-COST-opportunity
    return scores


def condition(f, mode, signal):
    labels = tuple('alert' if v else 'quiet' for v in signal)
    f.predict(labels if mode == 'signal' else ('default','default'))


def stable_argmax(scores):
    feasible = {i: v for i,v in scores.items() if v > 1e-12}
    if not feasible:
        return None
    best = max(feasible.values())
    return min(i for i,v in feasible.items() if best-v <= TIE_TOL)


def select(f, family, config, targets, weights, age, checked,
           remaining, time, task_rates, rng):
    # Pure decision interface: no scenario object, latent truth,
    # future tasks or future signals passed to this function.
    cand = [int(i) for i in targets if i not in checked]
    if not cand or remaining <= 0 or family == 'reuse':
        return None
    if family == 'always':
        return cand[0]
    if family == 'random_spread':
        # Exactly one check per two-step block, if feasible.
        return int(rng.choice(cand)) if time % 2 == 0 and not checked else None
    if family == 'ttl':
        age_threshold, pace = config
        # pace 1: at most one per step; pace 2: at most two.
        if len(checked) >= pace:
            return None
        i = max(cand, key=lambda j: (age[j],-j))
        return i if age[i] >= age_threshold else None
    if family in ('immediate','sequential'):
        depth, price = config
        scores = value_scores(f,cand,targets,weights,depth,task_rates,
                              remaining,time,price)
        return stable_argmax(scores)
    raise ValueError('Unknown acquisition policy')


def run(s, mode, prototype, task_rates, family, config, rng_namespace=SEED_NAMESPACE):
    if mode not in MODES:
        raise ValueError('Unknown signal mode')
    f = prototype.clone()
    mem = s.initial.copy()
    age = np.zeros(N,dtype=int)
    remaining = 2*HORIZON if family == 'always' else BUDGET
    rng = np.random.default_rng(np.random.SeedSequence([rng_namespace, 4, s.rep]))
    result = dict(loss=0., checks=0, early_checks=0, stale_checks=0,
                  missed_invalid=0, stale_returns=0, wrong=0, abstain=0,
                  correct=0, contamination=0)
    for t in range(HORIZON):
        # Expose current event signal and current task only.
        condition(f,mode,s.signals[t])
        age += 1
        targets, weights = s.targets[t], s.weights[t]
        checked = []
        for _ in range(min(2,remaining)):
            i = select(f,family,config,targets,weights,age,checked,
                       remaining,t,task_rates,rng)
            if i is None:
                break
            # Only here is current value revealed for this selected item.
            value = s.values[t,i]
            changed = int(value != mem[i])
            f.authoritative_lookup(i//3,i%3,changed)
            mem[i] = value
            age[i] = 0
            checked.append(i)
            remaining -= 1
            result['checks'] += 1
            result['stale_checks'] += changed
            result['early_checks'] += int(t < 8)
        p = vector(f)
        for i,w in zip(targets,weights):
            # Truth only consumed by evaluator following policy choice.
            action = 'REUSE' if i in checked else terminal_action(p[i],w,ABSTAIN)
            invalid = bool(mem[i] != s.values[t,i])
            result['missed_invalid'] += int(invalid and i not in checked)
            if action == 'ABSTAIN':
                result['abstain'] += 1
                result['loss'] += ABSTAIN
            elif invalid:
                result['stale_returns'] += 1
                result['wrong'] += 1
                result['loss'] += float(w)
            else:
                result['correct'] += 1
        result['contamination'] += int(np.sum(mem != s.values[t]))
        result['loss'] += COST*len(checked)
    assert remaining >= 0
    assert result['correct']+result['wrong']+result['abstain'] == 2*HORIZON
    assert result['checks'] <= (2*HORIZON if family=='always' else BUDGET)
    assert result['checks']+remaining == (2*HORIZON if family=='always' else BUDGET)
    return result


def common_history(s, mode, prototype, independent_prototype, rng_namespace=SEED_NAMESPACE):
    """Same pre-acquisition observations and refresh schedule for both models."""
    filters = [prototype.clone(),independent_prototype.clone()]
    mem = s.initial.copy()
    rng = np.random.default_rng(np.random.SeedSequence([rng_namespace, 5, s.rep]))
    rows = []
    for t in range(HORIZON):
        for f in filters:
            condition(f,mode,s.signals[t])
        p1,p2 = map(vector,filters)
        truth = (mem != s.values[t]).astype(int)
        for i in s.targets[t]:
            rows.append((s.rep,s.regime,mode,t,int(i),float(p1[i]),float(p2[i]),int(truth[i])))
        if t % 2 == 0:
            i = int(rng.choice(s.targets[t]))
            for f in filters:
                f.authoritative_lookup(i//3,i%3,int(truth[i]))
            mem[i] = s.values[t,i]
    return rows


def prototype(params):
    return PlannerFilter(params,np.ones(len(params))/len(params))
