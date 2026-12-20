import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# Configuration
# ==================================================

OUT = Path("V1/results/E02_5")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261219
N = 10
G = 2
K = 5
S = 2**K
T = 200
REPS = 30

BUDGETS = [1, 2]
DEPENDENCIES = [0.0, 0.85]

HAZARD = 0.025
AUDIT_COST = 5.0
AUDIT_INTERVAL = 5
DISCOUNT = 0.95
EPS = 1e-12

REGIMES = [
    "R01_stationary",
    "R02_abrupt",
    "R03_gradual",
    "R04_recovery",
    "R05_false_negative",
    "R06_false_positive",
    "R07_correlated_errors"
]

POLICIES = [
    "No_verification",
    "Independent_Fixed",
    "VAMP_Fixed",
    "VAMP_Audit_Fixed",
    "VAMP_Recal",
    "Informed"
]

STATES = (
    (
        np.arange(S)[:, None]
        >> np.arange(K)
    ) & 1
).astype(float)

BITS = STATES.astype(bool)

RESET = [
    np.arange(S) & ~(1 << j)
    for j in range(K)
]

protocol = {
    "experiment": "V-E02.5",
    "seed": SEED,
    "regimes": REGIMES,
    "policies": POLICIES,
    "replications": REPS,
    "time_steps": T,
    "budgets": BUDGETS,
    "dependency_fractions": DEPENDENCIES,
    "marginal_hazard": HAZARD,
    "audit_cost": AUDIT_COST,
    "audit_interval": AUDIT_INTERVAL,
    "discount": DISCOUNT,
    "nominal_sensitivity": 0.90,
    "nominal_specificity": 0.95,
    "prior_strength": 10,
    "correlated_error_fraction": 0.60,
    "dependency_parameters": "Known in dependency-aware policies",
    "informed_reference": "Known marginal reliability; not true state",
    "audit_budget": "Separate paid reference audit"
}

(OUT/"frozen_protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

# ==================================================
# Reliability profiles
# ==================================================

def reliability_profile(regime):

    se = np.full(T, 0.90)
    sp = np.full(T, 0.95)
    gamma = np.zeros(T)

    if regime == "R02_abrupt":

        se[100:] = 0.60
        sp[100:] = 0.65

    elif regime == "R03_gradual":

        se = np.linspace(0.90, 0.60, T)
        sp = np.linspace(0.95, 0.65, T)

    elif regime == "R04_recovery":

        se[:100] = 0.60
        sp[:100] = 0.65

    elif regime == "R05_false_negative":

        se[100:] = 0.55

    elif regime == "R06_false_positive":

        sp[100:] = 0.55

    elif regime == "R07_correlated_errors":

        gamma[100:] = 0.60

    return se, sp, gamma

# ==================================================
# Environmental transition model
# ==================================================

def transition_matrix(alpha):

    shared = alpha * HAZARD

    local = (
        (HAZARD - shared)
        / (1 - shared)
    )

    matrix = np.zeros((S, S))

    for i in range(S):

        for j in range(S):

            old = BITS[i]
            new = BITS[j]

            if np.any(old & ~new):
                continue

            newly_invalid = np.sum(
                ~old & new
            )

            remaining_valid = np.sum(
                ~old & ~new
            )

            matrix[i, j] = (
                (1-shared)
                * local**newly_invalid
                * (1-local)**remaining_valid
            )

        matrix[i, S-1] += shared

    return matrix

TRANSITIONS = {
    alpha: transition_matrix(alpha)
    for alpha in DEPENDENCIES
}

# ==================================================
# Matched environmental scenarios
# ==================================================

def make_scenario(regime, alpha, rep):

    # Common random numbers across policies,
    # reliability regimes and dependency settings.

    rng = np.random.default_rng(
        np.random.SeedSequence([
            SEED, rep
        ])
    )

    local_u = rng.random((T, N))
    shared_u = rng.random((T, G))

    verifier_u = rng.random((T, N))
    common_verifier_u = rng.random(T)
    common_selector = rng.random(T)

    tasks = np.array([
        rng.choice(N, 3, replace=False)
        for _ in range(T)
    ])

    stale_cost = rng.uniform(
        30, 150, (T, N)
    )

    repair_cost = rng.uniform(
        5, 35, N
    )

    check_cost = rng.uniform(
        1, 8, N
    )

    shared = alpha * HAZARD

    local = (
        (HAZARD-shared)
        / (1-shared)
    )

    drift = (
        (local_u < local)
        |
        np.repeat(
            shared_u < shared,
            K,
            axis=1
        )
    )

    se, sp, gamma = reliability_profile(
        regime
    )

    return {
        "drift": drift,
        "verifier_u": verifier_u,
        "common_verifier_u":
            common_verifier_u,
        "common_selector":
            common_selector,
        "tasks": tasks,
        "stale_cost": stale_cost,
        "repair_cost": repair_cost,
        "check_cost": check_cost,
        "se": se,
        "sp": sp,
        "gamma": gamma
    }

# ==================================================
# Bayesian belief operations
# ==================================================

def marginals(belief):

    return (
        belief @ STATES
    ).reshape(N)

def likelihood(item, y, se, sp):

    invalid = STATES[:, item % K]

    positive = (
        invalid * se
        + (1-invalid) * (1-sp)
    )

    return (
        positive if y == 1
        else 1-positive
    )

def observe(belief, item, y, se, sp):

    group = item // K

    posterior = (
        belief[group]
        * likelihood(
            item, y, se, sp
        )
    )

    evidence = posterior.sum()

    assert evidence > 0

    belief[group] = (
        posterior / evidence
    )

def reference_audit(belief, item, truth):

    group = item // K

    mask = (
        STATES[:, item % K]
        == int(truth)
    )

    posterior = (
        belief[group] * mask
    )

    evidence = posterior.sum()

    assert evidence > 0

    belief[group] = (
        posterior / evidence
    )

def repair_memory(belief, item):

    group = item // K

    belief[group] = np.bincount(
        RESET[item % K],
        weights=belief[group],
        minlength=S
    )

def decision_risk(p, task, loss, repair):

    return float(
        np.minimum(
            p[task] * loss[task],
            repair[task]
        ).sum()
    )

# ==================================================
# Vectorised verification value
# ==================================================

def choose_check(
    belief, task, loss, repair,
    cost, available, se, sp
):

    p = marginals(belief)

    current = decision_risk(
        p, task, loss, repair
    )

    expected = np.zeros(N)

    for y in [0, 1]:

        for group in range(G):

            # Candidate-by-state likelihood.

            positive = (
                STATES.T * se
                + (1-STATES.T) * (1-sp)
            )

            like = (
                positive if y == 1
                else 1-positive
            )

            weighted = (
                like * belief[group][None, :]
            )

            evidence = weighted.sum(axis=1)

            # Unnormalised posterior marginals.

            numerator = (
                evidence[:, None]
                * p[None, :]
            )

            group_slice = slice(
                group*K,
                (group+1)*K
            )

            numerator[:, group_slice] = (
                weighted @ STATES
            )

            expected[group_slice] += (
                np.minimum(
                    numerator[:, task]
                    * loss[task],
                    evidence[:, None]
                    * repair[task]
                ).sum(axis=1)
            )

    values = (
        current - expected - cost
    )

    values[~available] = -np.inf

    item = int(np.argmax(values))

    if values[item] <= EPS:
        return None

    return item

# ==================================================
# Discounted audit-based calibration
# ==================================================

class ReliabilityEstimator:

    def __init__(self):

        self.prior = np.array([
            9.0, 1.0,
            9.5, 0.5
        ])

        self.counts = np.zeros(4)

    def advance(self):

        self.counts *= DISCOUNT

    def update(self, truth, prediction):

        if truth:

            idx = (
                0 if prediction == 1
                else 1
            )

        else:

            idx = (
                2 if prediction == 0
                else 3
            )

        self.counts[idx] += 1

    def estimate(self):

        a, b, c, d = (
            self.prior + self.counts
        )

        return (
            float(a/(a+b)),
            float(c/(c+d))
        )

# ==================================================
# Closed-loop simulation
# ==================================================

def simulate(policy, alpha, budget, scenario):

    assumed_alpha = (
        0.0
        if policy in [
            "Independent_Fixed",
            "No_verification"
        ]
        else alpha
    )

    matrix = TRANSITIONS[
        assumed_alpha
    ]

    belief = np.zeros((G, S))
    belief[:, 0] = 1.0

    state = np.zeros(N, dtype=bool)

    estimator = ReliabilityEstimator()

    audit_enabled = policy in [
        "VAMP_Audit_Fixed",
        "VAMP_Recal"
    ]

    totals = {
        "stale_loss": 0.0,
        "verification_cost": 0.0,
        "repair_cost": 0.0,
        "audit_cost": 0.0,
        "checks": 0,
        "audits": 0,
        "repairs": 0,
        "stale_reuses": 0,
        "audited_invalid": 0,
        "audited_valid": 0
    }

    trace = []

    max_mass_error = 0.0
    valid_budget = True
    valid_audits = True
    valid_probabilities = True

    for t in range(T):

        estimator.advance()

        state |= scenario["drift"][t]

        belief = belief @ matrix

        task = scenario["tasks"][t]
        loss = scenario["stale_cost"][t]
        repair = scenario["repair_cost"]
        cost = scenario["check_cost"]

        true_se = scenario["se"][t]
        true_sp = scenario["sp"][t]

        gamma = scenario["gamma"][t]

        if policy == "Informed":

            se, sp = true_se, true_sp

        elif policy == "VAMP_Recal":

            se, sp = estimator.estimate()

        else:

            se, sp = 0.90, 0.95

        # Estimates used before current audit.

        pre_se, pre_sp = se, sp

        step_check_cost = 0.0
        step_audit_cost = 0.0
        step_repair_cost = 0.0
        step_stale_loss = 0.0

        checks = 0
        audits = 0
        stale_reuses = 0

        available = np.ones(
            N, dtype=bool
        )

        if policy != "No_verification":

            for _ in range(budget):

                item = choose_check(
                    belief,
                    task,
                    loss,
                    repair,
                    cost,
                    available,
                    se,
                    sp
                )

                if item is None:
                    break

                available[item] = False

                truth = bool(state[item])

                # Common uniform mixture:
                # preserves marginal verifier reliability
                # but induces within-step error dependence.

                if (
                    scenario["common_selector"][t]
                    < gamma
                ):

                    u = scenario[
                        "common_verifier_u"
                    ][t]

                else:

                    u = scenario[
                        "verifier_u"
                    ][t, item]

                error_probability = (
                    1-true_se
                    if truth
                    else 1-true_sp
                )

                error = (
                    u < error_probability
                )

                y = int(truth ^ error)

                observe(
                    belief,
                    item,
                    y,
                    se,
                    sp
                )

                checks += 1

                step_check_cost += cost[item]

                # Audit the first selected item
                # on scheduled audit steps.
                #
                # Ground truth becomes accessible
                # to the policy only after charging
                # the reference audit.

                if (
                    audit_enabled
                    and t % AUDIT_INTERVAL == 0
                    and audits == 0
                ):

                    step_audit_cost += AUDIT_COST
                    audits += 1

                    reference_audit(
                        belief,
                        item,
                        truth
                    )

                    totals[
                        "audited_invalid"
                        if truth
                        else "audited_valid"
                    ] += 1

                    if policy == "VAMP_Recal":

                        estimator.update(
                            truth, y
                        )

                        se, sp = (
                            estimator.estimate()
                        )

        p = marginals(belief)

        brier = float(
            np.mean(
                (p-state.astype(float))**2
            )
        )

        # Task-conditioned reuse or repair.

        for item in task:

            if p[item]*loss[item] > repair[item]:

                step_repair_cost += (
                    repair[item]
                )

                totals["repairs"] += 1

                state[item] = False

                repair_memory(
                    belief,
                    item
                )

            elif state[item]:

                step_stale_loss += (
                    loss[item]
                )

                stale_reuses += 1

        totals["checks"] += checks
        totals["audits"] += audits

        totals["stale_reuses"] += (
            stale_reuses
        )

        totals["stale_loss"] += (
            step_stale_loss
        )

        totals["verification_cost"] += (
            step_check_cost
        )

        totals["repair_cost"] += (
            step_repair_cost
        )

        totals["audit_cost"] += (
            step_audit_cost
        )

        total_step_loss = (
            step_stale_loss
            + step_check_cost
            + step_repair_cost
            + step_audit_cost
        )

        mass_error = float(
            np.max(np.abs(
                belief.sum(axis=1)-1
            ))
        )

        max_mass_error = max(
            max_mass_error,
            mass_error
        )

        valid_budget &= checks <= budget

        valid_audits &= (
            audits <= 1
            and audits <= checks
            and (
                audits == 0
                or t % AUDIT_INTERVAL == 0
            )
        )

        valid_probabilities &= bool(
            np.all(
                (p >= -1e-10)
                & (p <= 1+1e-10)
            )
        )

        trace.append({
            "time": t,
            "true_se": true_se,
            "true_sp": true_sp,
            "estimated_se": pre_se,
            "estimated_sp": pre_sp,
            "error_correlation_mixture": gamma,
            "total_loss": total_step_loss,
            "stale_loss": step_stale_loss,
            "verification_cost":
                step_check_cost,
            "repair_cost":
                step_repair_cost,
            "audit_cost":
                step_audit_cost,
            "checks": checks,
            "audits": audits,
            "stale_reuses": stale_reuses,
            "brier": brier
        })

    total_loss = sum(
        totals[key]
        for key in [
            "stale_loss",
            "verification_cost",
            "repair_cost",
            "audit_cost"
        ]
    )

    result = {
        **totals,
        "total_loss": total_loss,
        "loss_per_step": total_loss/T,
        "mean_brier": np.mean([
            x["brier"] for x in trace
        ]),
        "se_mae": np.mean([
            abs(
                x["estimated_se"]
                - x["true_se"]
            )
            for x in trace
        ]),
        "sp_mae": np.mean([
            abs(
                x["estimated_sp"]
                - x["true_sp"]
            )
            for x in trace
        ]),
        "max_mass_error": max_mass_error,
        "valid_budget": valid_budget,
        "valid_audits": valid_audits,
        "valid_probabilities":
            valid_probabilities
    }

    return result, trace

# ==================================================
# Analytical prechecks
# ==================================================

print("="*70)
print("VAMP V1 - E02.5 VERIFIER RECALIBRATION")
print("="*70)

transition_error = max(
    np.max(
        np.abs(m.sum(axis=1)-1)
    )
    for m in TRANSITIONS.values()
)

assert transition_error < 1e-12

assert all(
    np.all(m >= 0)
    for m in TRANSITIONS.values()
)

for alpha in DEPENDENCIES:

    p = TRANSITIONS[alpha][0] @ STATES

    assert np.allclose(p, HAZARD)

estimator = ReliabilityEstimator()

assert np.allclose(
    estimator.estimate(),
    [0.90, 0.95]
)

estimator.update(True, 0)

assert estimator.estimate()[0] < 0.90

estimator.update(False, 1)

assert estimator.estimate()[1] < 0.95

test_belief = np.full(
    (G, S), 1/S
)

reference_audit(
    test_belief, 0, True
)

assert np.isclose(
    marginals(test_belief)[0],
    1.0
)

repair_memory(
    test_belief, 0
)

assert np.isclose(
    marginals(test_belief)[0],
    0.0
)

# Compare vectorised verification selection
# against direct scalar posterior evaluation.

rng_test = np.random.default_rng(
    SEED+100
)

max_voi_error = 0.0

for _ in range(50):

    b = rng_test.random((G, S))

    b /= b.sum(
        axis=1,
        keepdims=True
    )

    task = rng_test.choice(
        N, 3, replace=False
    )

    loss = rng_test.uniform(
        30, 150, N
    )

    repair = rng_test.uniform(
        5, 35, N
    )

    cost = rng_test.uniform(
        1, 8, N
    )

    se, sp = 0.80, 0.85

    current = decision_risk(
        marginals(b),
        task,
        loss,
        repair
    )

    scalar = []

    for item in range(N):

        expected = 0.0

        for y in [0, 1]:

            group = item//K

            evidence = np.sum(
                b[group]
                * likelihood(
                    item, y, se, sp
                )
            )

            posterior = b.copy()

            observe(
                posterior,
                item,
                y,
                se,
                sp
            )

            expected += (
                evidence
                * decision_risk(
                    marginals(posterior),
                    task,
                    loss,
                    repair
                )
            )

        scalar.append(
            current-expected-cost[item]
        )

    selected = choose_check(
        b,
        task,
        loss,
        repair,
        cost,
        np.ones(N, dtype=bool),
        se,
        sp
    )

    reference = int(np.argmax(scalar))

    if scalar[reference] <= EPS:

        assert selected is None

    else:

        assert selected is not None

        error = abs(
            scalar[selected]
            - scalar[reference]
        )

        max_voi_error = max(
            max_voi_error,
            error
        )

assert max_voi_error < 1e-9

print("Analytical prechecks: PASS")

# ==================================================
# Main experiment
# ==================================================

start = time.perf_counter()

rows = []
temporal_rows = []

for regime in REGIMES:

    for alpha in DEPENDENCIES:

        for rep in range(REPS):

            scenario = make_scenario(
                regime, alpha, rep
            )

            for budget in BUDGETS:

                for policy in POLICIES:

                    result, trace = simulate(
                        policy,
                        alpha,
                        budget,
                        scenario
                    )

                    keys = {
                        "regime": regime,
                        "dependency": alpha,
                        "replication": rep,
                        "budget": budget,
                        "policy": policy
                    }

                    rows.append({
                        **keys,
                        **result
                    })

                    # Preserve ten-step blocks
                    # for temporal analysis.

                    tr = pd.DataFrame(trace)

                    tr["block"] = (
                        tr["time"]//10
                    )

                    blocks = tr.groupby(
                        "block"
                    ).mean(
                        numeric_only=True
                    ).reset_index()

                    for record in blocks.to_dict(
                        orient="records"
                    ):

                        temporal_rows.append({
                            **keys,
                            **record
                        })

            if (rep+1)%10 == 0:

                print(
                    f"{regime:24s} "
                    f"alpha={alpha:.2f} "
                    f"{rep+1}/{REPS} "
                    f"elapsed="
                    f"{time.perf_counter()-start:.1f}s",
                    flush=True
                )

        pd.DataFrame(rows).to_csv(
            OUT/"checkpoint_trials.csv",
            index=False
        )

        pd.DataFrame(
            temporal_rows
        ).to_csv(
            OUT/"checkpoint_temporal.csv",
            index=False
        )

df = pd.DataFrame(rows)

temporal = pd.DataFrame(
    temporal_rows
)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

temporal.to_csv(
    OUT/"temporal_results.csv",
    index=False
)

# ==================================================
# Statistical analysis
# ==================================================

GROUP = [
    "regime",
    "dependency",
    "budget",
    "policy"
]

METRICS = [
    "loss_per_step",
    "total_loss",
    "stale_loss",
    "verification_cost",
    "repair_cost",
    "audit_cost",
    "checks",
    "audits",
    "stale_reuses",
    "mean_brier",
    "se_mae",
    "sp_mae",
    "audited_invalid",
    "audited_valid"
]

summary = df.groupby(
    GROUP
)[METRICS].mean().reset_index()

summary.to_csv(
    OUT/"policy_summary.csv",
    index=False
)

comparison = summary.pivot(
    index=[
        "regime",
        "dependency",
        "budget"
    ],
    columns="policy",
    values="loss_per_step"
).reset_index()

comparison.to_csv(
    OUT/"loss_comparison.csv",
    index=False
)

paired = df.pivot(
    index=[
        "regime",
        "dependency",
        "replication",
        "budget"
    ],
    columns="policy",
    values="loss_per_step"
).reset_index()

CONTRASTS = {
    "Recal_vs_fixed": (
        "VAMP_Fixed",
        "VAMP_Recal"
    ),
    "Recal_vs_audit_fixed": (
        "VAMP_Audit_Fixed",
        "VAMP_Recal"
    ),
    "Audit_fixed_vs_fixed": (
        "VAMP_Fixed",
        "VAMP_Audit_Fixed"
    ),
    "Recal_vs_independent": (
        "Independent_Fixed",
        "VAMP_Recal"
    ),
    "Recal_vs_no_verification": (
        "No_verification",
        "VAMP_Recal"
    )
}

for name, (base, method) in (
    CONTRASTS.items()
):

    paired[name] = (
        paired[base]
        - paired[method]
    )

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

rng_boot = np.random.default_rng(
    SEED+1
)

bootstrap_rows = []

for keys, group in paired.groupby([
    "regime",
    "dependency",
    "budget"
]):

    regime, alpha, budget = keys

    for name in CONTRASTS:

        x = group[name].to_numpy()

        idx = rng_boot.integers(
            0,
            len(x),
            size=(2000, len(x))
        )

        means = x[idx].mean(axis=1)

        bootstrap_rows.append({
            "regime": regime,
            "dependency": alpha,
            "budget": budget,
            "contrast": name,
            "mean_gain": x.mean(),
            "ci_lower":
                np.quantile(means, 0.025),
            "ci_upper":
                np.quantile(means, 0.975),
            "win_rate":
                np.mean(x > 1e-9),
            "tie_rate":
                np.mean(abs(x) <= 1e-9),
            "loss_rate":
                np.mean(x < -1e-9)
        })

boot = pd.DataFrame(
    bootstrap_rows
)

boot.to_csv(
    OUT/"paired_bootstrap.csv",
    index=False
)

# ==================================================
# Phase-specific performance
# ==================================================

temporal["phase"] = np.where(
    temporal["block"] < 10,
    "first_half",
    "second_half"
)

phase = temporal.groupby(
    GROUP+["replication", "phase"]
)[
    [
        "total_loss",
        "stale_loss",
        "audit_cost",
        "brier"
    ]
].mean().reset_index()

phase.to_csv(
    OUT/"phase_results.csv",
    index=False
)

phase_summary = phase.groupby(
    GROUP+["phase"]
).mean(
    numeric_only=True
).reset_index()

phase_summary.to_csv(
    OUT/"phase_summary.csv",
    index=False
)

calibration = summary[
    summary["policy"].isin([
        "VAMP_Fixed",
        "VAMP_Audit_Fixed",
        "VAMP_Recal",
        "Informed"
    ])
][
    GROUP+[
        "se_mae",
        "sp_mae",
        "audits",
        "audit_cost",
        "audited_invalid",
        "audited_valid",
        "mean_brier"
    ]
]

calibration.to_csv(
    OUT/"calibration_summary.csv",
    index=False
)

temporal_summary = temporal.groupby(
    GROUP+["block"]
).mean(
    numeric_only=True
).reset_index()

temporal_summary.to_csv(
    OUT/"temporal_summary.csv",
    index=False
)

# ==================================================
# Figures - 600 dpi
# ==================================================

g = comparison[
    (comparison["dependency"] == 0.85)
    & (comparison["budget"] == 2)
]

plot_policies = [
    "Independent_Fixed",
    "VAMP_Fixed",
    "VAMP_Audit_Fixed",
    "VAMP_Recal",
    "Informed"
]

ax = g.set_index(
    "regime"
)[plot_policies].plot(
    kind="bar",
    figsize=(13, 7)
)

ax.set_ylabel(
    "Mean decision loss per step"
)

ax.set_xlabel("Reliability regime")

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    OUT/"reliability_policy_comparison.png",
    dpi=600
)

plt.close()

for regime in REGIMES:

    sub = temporal_summary[
        (temporal_summary["regime"] == regime)
        &
        (temporal_summary["dependency"] == 0.85)
        &
        (temporal_summary["budget"] == 2)
        &
        (temporal_summary["policy"] == "VAMP_Recal")
    ]

    x = sub["block"]*10+4.5

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        x,
        sub["true_se"],
        linestyle="--",
        label="True sensitivity"
    )

    ax.plot(
        x,
        sub["estimated_se"],
        label="Estimated sensitivity"
    )

    ax.plot(
        x,
        sub["true_sp"],
        linestyle="--",
        label="True specificity"
    )

    ax.plot(
        x,
        sub["estimated_sp"],
        label="Estimated specificity"
    )

    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Verifier reliability")
    ax.set_title(regime)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUT/f"{regime}_calibration.png",
        dpi=600
    )

    plt.close(fig)

g = boot[
    (boot["dependency"] == 0.85)
    &
    (boot["budget"] == 2)
    &
    (
        boot["contrast"]
        == "Recal_vs_audit_fixed"
    )
].reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(11, 6)
)

x = np.arange(len(g))

ax.errorbar(
    x,
    g["mean_gain"],
    yerr=[
        g["mean_gain"]-g["ci_lower"],
        g["ci_upper"]-g["mean_gain"]
    ],
    fmt="o",
    capsize=4
)

ax.axhline(
    0,
    linestyle="--"
)

ax.set_xticks(x)

ax.set_xticklabels(
    g["regime"],
    rotation=20,
    ha="right"
)

ax.set_ylabel(
    "Paired recalibration gain"
)

fig.tight_layout()

fig.savefig(
    OUT/"paired_recalibration_gain.png",
    dpi=600
)

plt.close(fig)

# ==================================================
# Final validation
# ==================================================

audit_rows = df[
    df["policy"].isin([
        "VAMP_Audit_Fixed",
        "VAMP_Recal"
    ])
]

non_audit_rows = df[
    ~df["policy"].isin([
        "VAMP_Audit_Fixed",
        "VAMP_Recal"
    ])
]

ind_control = paired[
    paired["dependency"] == 0
]

informed = df[
    df["policy"] == "Informed"
]

no_check = paired.pivot(
    index=[
        "regime",
        "dependency",
        "replication"
    ],
    columns="budget",
    values="No_verification"
)

reconstructed = temporal.groupby(
    GROUP+["replication"]
)["total_loss"].sum().reset_index()

reconstructed["total_loss"] *= 10

merged = reconstructed.merge(
    df[
        GROUP+[
            "replication",
            "total_loss"
        ]
    ],
    on=GROUP+["replication"],
    suffixes=("_temporal", "_trial"),
    validate="one_to_one"
)

max_temporal_error = float(
    np.max(np.abs(
        merged["total_loss_temporal"]
        - merged["total_loss_trial"]
    ))
)

tests = {
    "complete_policy_design":
        bool(len(df) == 5040),

    "complete_paired_design":
        bool(len(paired) == 840),

    "complete_temporal_design":
        bool(len(temporal) == 100800),

    "complete_bootstrap_design":
        bool(len(boot) == 140),

    "unique_policy_records":
        bool(not df.duplicated(
            GROUP+["replication"]
        ).any()),

    "finite_primary_metrics":
        bool(np.isfinite(
            df[METRICS].to_numpy()
        ).all()),

    "loss_decomposition":
        bool(np.allclose(
            df["total_loss"],
            df["stale_loss"]
            + df["verification_cost"]
            + df["repair_cost"]
            + df["audit_cost"]
        )),

    "valid_verification_budgets":
        bool(df["valid_budget"].all()),

    "valid_audit_schedule":
        bool(df["valid_audits"].all()),

    "audit_count_limit":
        bool((
            audit_rows["audits"]
            <= T//AUDIT_INTERVAL
        ).all()),

    "audit_cost_accounting":
        bool(np.allclose(
            df["audit_cost"],
            df["audits"]*AUDIT_COST
        )),

    "no_unauthorised_audits":
        bool((
            non_audit_rows["audits"] == 0
        ).all()),

    "audit_label_accounting":
        bool((
            df["audits"]
            == df["audited_invalid"]
            + df["audited_valid"]
        ).all()),

    "valid_probabilities":
        bool(df[
            "valid_probabilities"
        ].all()),

    "normalised_beliefs":
        bool(
            df["max_mass_error"].max()
            < 1e-9
        ),

    "valid_brier_scores":
        bool(
            df["mean_brier"]
            .between(0, 1).all()
        ),

    "normalised_transitions":
        bool(transition_error < 1e-12),

    "scalar_voi_equivalence":
        bool(max_voi_error < 1e-9),

    "independent_control_equivalence":
        bool(np.allclose(
            ind_control["Independent_Fixed"],
            ind_control["VAMP_Fixed"]
        )),

    "informed_reliability_equivalence":
        bool(
            informed["se_mae"].max() < 1e-12
            and
            informed["sp_mae"].max() < 1e-12
        ),

    "no_verification_budget_invariance":
        bool(np.allclose(
            no_check[1],
            no_check[2]
        )),

    "complete_temporal_trial_matching":
        bool(len(merged) == len(df)),

    "temporal_trial_loss_equivalence":
        bool(max_temporal_error < 1e-7)
}

report = {
    "experiment": "V-E02.5",
    "seed": SEED,
    "policy_evaluations": len(df),
    "policy_time_steps": len(df)*T,
    "paired_conditions": len(paired),
    "temporal_records": len(temporal),
    "max_voi_selection_error":
        max_voi_error,
    "max_temporal_loss_error":
        max_temporal_error,
    "max_probability_mass_error":
        float(df["max_mass_error"].max()),
    "elapsed_seconds":
        time.perf_counter()-start,
    "tests": tests,
    "passed": sum(tests.values()),
    "failed":
        len(tests)-sum(tests.values())
}

(OUT/"summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("-"*70)
print("LOSS COMPARISON")

print(
    comparison.round(6)
    .to_string(index=False)
)

print("-"*70)
print("CALIBRATION SUMMARY")

print(
    calibration.round(6)
    .to_string(index=False)
)

print("-"*70)
print("PRIMARY PAIRED CONTRASTS")

print(
    boot[
        boot["contrast"].isin([
            "Recal_vs_fixed",
            "Recal_vs_audit_fixed",
            "Audit_fixed_vs_fixed"
        ])
    ].round(6).to_string(index=False)
)

print("-"*70)
print("VALIDATION")

for name, passed in tests.items():

    print(
        f"{name:48s} "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("-"*70)
print(json.dumps(report, indent=2))

print("Outputs:", OUT.resolve())

if not all(tests.values()):

    raise SystemExit(
        "E02.5 VALIDATION FAILED"
    )

print(
    "E02.5: ALL VALIDATION TESTS PASSED"
)
