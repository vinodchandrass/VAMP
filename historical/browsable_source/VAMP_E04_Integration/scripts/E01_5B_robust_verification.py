import json
import time
from pathlib import Path
from itertools import product
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("V1/results/E01_5B")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261212
N = 5
TRIALS = 300
BUDGET = 3
HORIZON = 2
TOL = 1e-8

CORRELATIONS = [0.0, 0.5, 1.0]
ACCURACIES = [0.60, 0.80, 0.95]
ERROR_CORRELATIONS = [0.0, 0.3, 0.6]

MODELS = list(product(
    ACCURACIES,
    ERROR_CORRELATIONS
))

M = len(MODELS)

POLICIES = [
    "no_verification",
    "correctly_specified",
    "independence_assumption",
    "overconfident",
    "VAMP_BMA",
    "VAMP_R"
]

STATES = np.array(
    list(product([0, 1], repeat=N))
)

ACTIONS = STATES.copy()

rng = np.random.default_rng(SEED)

# Error model:
# With probability gamma, all checks share
# one Bernoulli error.
# Otherwise, errors are independent.
# Each check retains marginal accuracy a.

def likelihood(history, accuracy, gamma):

    if not history:
        return np.ones(len(STATES))

    items = [i for i, y in history]
    outcomes = np.array(
        [y for i, y in history]
    )

    errors = (
        STATES[:, items] != outcomes
    )

    independent = np.prod(
        np.where(
            errors,
            1-accuracy,
            accuracy
        ),
        axis=1
    )

    all_correct = np.all(
        ~errors, axis=1
    )

    all_wrong = np.all(
        errors, axis=1
    )

    shared = (
        accuracy*all_correct
        +(1-accuracy)*all_wrong
    )

    return (
        (1-gamma)*independent
        +gamma*shared
    )

@lru_cache(None)
def likelihood_matrix(history):

    return np.asarray([
        likelihood(history, a, g)
        for a, g in MODELS
    ])

@lru_cache(None)
def overconfident_likelihood(history):

    return likelihood(
        history, 0.99, 0.0
    )

def extend(history, i, y):

    return tuple(sorted(
        history+((i,y),)
    ))

def remaining(history):

    checked = {
        i for i, y in history
    }

    return [
        i for i in range(N)
        if i not in checked
    ]

def make_prior(p, rho):

    independent = np.prod(
        np.where(
            STATES == 1,
            p,
            1-p
        ),
        axis=1
    )

    shared = np.zeros(len(STATES))
    shared[0] = 1-p
    shared[-1] = p

    return (
        (1-rho)*independent
        +rho*shared
    )

def analyse(p, rho, stale, repair, costs):

    prior = make_prior(p, rho)

    loss = np.asarray([
        np.sum(
            a*repair
            +(1-a)*STATES*stale,
            axis=1
        )
        for a in ACTIONS
    ])

    @lru_cache(None)
    def true_joint(history):

        return (
            likelihood_matrix(history)
            *prior[None, :]
        )

    @lru_cache(None)
    def assumed_joint(history, model):

        if model == "BMA":

            return true_joint(
                history
            ).mean(axis=0)

        if model == "OVER":

            return (
                prior
                *overconfident_likelihood(
                    history
                )
            )

        return true_joint(
            history
        )[model]

    @lru_cache(None)
    def risk(history, model):

        b = assumed_joint(
            history, model
        )

        return float(
            np.min(loss @ b)/b.sum()
        )

    @lru_cache(None)
    def plan(history, depth, model):

        best = risk(history, model)
        choice = -1

        if depth == 0:
            return best, choice

        mass = assumed_joint(
            history, model
        ).sum()

        for i in remaining(history):

            value = float(costs[i])

            for y in [0, 1]:

                new = extend(
                    history, i, y
                )

                prob = (
                    assumed_joint(
                        new, model
                    ).sum()/mass
                )

                value += (
                    prob
                    *plan(
                        new,
                        depth-1,
                        model
                    )[0]
                )

            if value < best-TOL:

                best = value
                choice = i

        return best, choice

    # Evaluate one common policy under
    # all nine true reliability models.
    #
    # Metrics:
    # decision loss, verification cost,
    # checks, stale reuse,
    # unnecessary repair, Brier score.

    def evaluate(model, no_check=False):

        result = np.zeros((M, 6))

        def walk(history, budget, spent):

            if budget == 0 or no_check:

                i = -1

            else:

                _, i = plan(
                    history,
                    min(HORIZON, budget),
                    model
                )

            if i != -1:

                for y in [0, 1]:

                    walk(
                        extend(history, i, y),
                        budget-1,
                        spent+costs[i]
                    )

                return

            assumed = assumed_joint(
                history, model
            )

            assumed = (
                assumed/assumed.sum()
            )

            action_index = int(
                np.argmin(loss @ assumed)
            )

            action = ACTIONS[action_index]

            actual = true_joint(history)
            masses = actual.sum(axis=1)

            invalid_mass = actual @ STATES

            valid_mass = (
                masses[:, None]
                -invalid_mass
            )

            assumed_probability = (
                assumed @ STATES
            )

            result[:, 0] += (
                actual @ loss[action_index]
            )

            result[:, 1] += (
                masses*spent
            )

            result[:, 2] += (
                masses*len(history)
            )

            result[:, 3] += (
                invalid_mass @ (1-action)
            )

            result[:, 4] += (
                valid_mass @ action
            )

            result[:, 5] += np.mean(
                invalid_mass
                *(1-assumed_probability)**2
                +valid_mass
                *assumed_probability**2,
                axis=1
            )

        walk((), BUDGET, 0.0)

        return result

    candidates = {
        "NO": evaluate(
            "BMA",
            no_check=True
        ),
        "BMA": evaluate("BMA"),
        "OVER": evaluate("OVER")
    }

    for k in range(M):

        candidates[k] = evaluate(k)

    baseline = (
        candidates["NO"][:, 0]
        +candidates["NO"][:, 1]
    )

    # VAMP-R selects one policy before
    # learning which true model applies.
    # It cannot choose a different policy
    # for each true reliability condition.

    robust_pool = (
        ["NO", "BMA", "OVER"]
        +list(range(M))
    )

    robust_choice = "NO"
    robust_mean = float(
        baseline.mean()
    )

    admissible_count = 0

    for candidate in robust_pool:

        metrics = candidates[candidate]

        total = (
            metrics[:, 0]
            +metrics[:, 1]
        )

        worst_excess = float(
            np.max(total-baseline)
        )

        if worst_excess <= TOL:

            admissible_count += 1

            mean_loss = float(
                total.mean()
            )

            if mean_loss < robust_mean-TOL:

                robust_choice = candidate
                robust_mean = mean_loss

    robust_metrics = candidates[
        robust_choice
    ]

    robust_total = (
        robust_metrics[:, 0]
        +robust_metrics[:, 1]
    )

    worst_excess = float(
        np.max(robust_total-baseline)
    )

    rows = []

    for k, (accuracy, gamma) in enumerate(
        MODELS
    ):

        independent_index = MODELS.index(
            (accuracy, 0.0)
        )

        mapping = {
            "no_verification":
                candidates["NO"],
            "correctly_specified":
                candidates[k],
            "independence_assumption":
                candidates[independent_index],
            "overconfident":
                candidates["OVER"],
            "VAMP_BMA":
                candidates["BMA"],
            "VAMP_R":
                robust_metrics
        }

        for policy, metrics in mapping.items():

            d, c, n, s, u, b = metrics[k]

            rows.append({
                "policy": policy,
                "accuracy": accuracy,
                "error_correlation": gamma,
                "decision_loss": d,
                "verification_cost": c,
                "total_loss": d+c,
                "expected_checks": n,
                "expected_stale_reuse": s,
                "expected_unnecessary_repair": u,
                "brier_score": b,
                "robust_choice": str(
                    robust_choice
                ),
                "robust_worst_excess":
                    worst_excess,
                "admissible_candidates":
                    admissible_count
            })

    return rows

print("="*70)
print("VAMP V1 - E01.5B ROBUST VERIFICATION")
print("="*70)

scenarios = []

for trial in range(TRIALS):

    scenarios.append({
        "p": rng.uniform(0.05, 0.45),
        "stale": rng.uniform(30, 150, N),
        "repair": rng.uniform(5, 35, N),
        "costs": rng.uniform(1, 12, N)
    })

rows = []
start = time.perf_counter()

for rho in CORRELATIONS:

    for trial, s in enumerate(scenarios):

        results = analyse(
            s["p"],
            rho,
            s["stale"],
            s["repair"],
            s["costs"]
        )

        for result in results:

            result["trial"] = trial
            result["correlation"] = rho

            rows.append(result)

        if (trial+1) % 50 == 0:

            print(
                f"rho={rho:.2f} "
                f"completed={trial+1}/{TRIALS}"
            )

df = pd.DataFrame(rows)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

keys = [
    "accuracy",
    "error_correlation",
    "correlation"
]

summary = df.groupby(
    keys+["policy"]
).agg(
    trials=("trial", "count"),
    mean_total_loss=("total_loss", "mean"),
    mean_decision_loss=("decision_loss", "mean"),
    mean_verification_cost=(
        "verification_cost", "mean"
    ),
    mean_checks=("expected_checks", "mean"),
    mean_stale_reuse=(
        "expected_stale_reuse", "mean"
    ),
    mean_unnecessary_repair=(
        "expected_unnecessary_repair", "mean"
    ),
    mean_brier=("brier_score", "mean")
).reset_index()

summary.to_csv(
    OUT/"policy_summary.csv",
    index=False
)

paired = df.pivot(
    index=keys+["trial"],
    columns="policy",
    values="total_loss"
).reset_index()

for policy in POLICIES:

    paired[policy+"_harmful"] = (
        paired[policy]
        >paired.no_verification+TOL
    )

paired["robust_vs_BMA"] = (
    paired.VAMP_BMA-paired.VAMP_R
)

paired["robust_vs_overconfident"] = (
    paired.overconfident-paired.VAMP_R
)

paired["robust_vs_no_verification"] = (
    paired.no_verification-paired.VAMP_R
)

paired["robust_excess_vs_informed"] = (
    paired.VAMP_R
    -paired.correctly_specified
)

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

comparison = paired.groupby(
    keys
)[POLICIES].mean().reset_index()

comparison.to_csv(
    OUT/"condition_comparison.csv",
    index=False
)

harmful = []

for condition, group in paired.groupby(keys):

    for policy in POLICIES:

        harmful.append({
            "accuracy": condition[0],
            "error_correlation": condition[1],
            "correlation": condition[2],
            "policy": policy,
            "harmful_rate":
                group[policy+"_harmful"].mean()
        })

harmful = pd.DataFrame(harmful)

harmful.to_csv(
    OUT/"harmful_verification.csv",
    index=False
)

# Robust selection audit:
# one choice per scenario and memory
# correlation, shared by all true models.

robust = df[
    df.policy == "VAMP_R"
].copy()

selection = robust.groupby(
    ["correlation", "trial"]
).agg(
    robust_choice=("robust_choice", "first"),
    unique_choices=("robust_choice", "nunique"),
    worst_excess=("robust_worst_excess", "max"),
    admissible_candidates=(
        "admissible_candidates", "first"
    )
).reset_index()

selection.to_csv(
    OUT/"robust_selection_audit.csv",
    index=False
)

selection_summary = selection.groupby(
    ["correlation", "robust_choice"]
).size().reset_index(name="count")

selection_summary.to_csv(
    OUT/"robust_selection_summary.csv",
    index=False
)

# Paired bootstrap at scenario level.

boot_rng = np.random.default_rng(SEED+1)

bootstrap = []

metrics = [
    "robust_vs_BMA",
    "robust_vs_overconfident",
    "robust_vs_no_verification",
    "robust_excess_vs_informed"
]

for condition, group in paired.groupby(keys):

    indices = boot_rng.integers(
        0, len(group),
        size=(2000, len(group))
    )

    for metric in metrics:

        values = group[metric].to_numpy()

        samples = values[indices].mean(
            axis=1
        )

        bootstrap.append({
            "accuracy": condition[0],
            "error_correlation": condition[1],
            "correlation": condition[2],
            "metric": metric,
            "mean": values.mean(),
            "ci_lower": np.quantile(
                samples, 0.025
            ),
            "ci_upper": np.quantile(
                samples, 0.975
            ),
            "positive_rate":
                np.mean(values > TOL),
            "negative_rate":
                np.mean(values < -TOL)
        })

pd.DataFrame(bootstrap).to_csv(
    OUT/"paired_bootstrap.csv",
    index=False
)

# Mathematical validation of likelihoods.

normalisation_error = 0.0
marginal_accuracy_error = 0.0
error_correlation_error = 0.0

for accuracy, gamma in MODELS:

    total = np.zeros(len(STATES))

    for outcomes in product(
        [0, 1], repeat=N
    ):

        history = tuple(
            zip(range(N), outcomes)
        )

        total += likelihood(
            history, accuracy, gamma
        )

    normalisation_error = max(
        normalisation_error,
        float(np.max(abs(total-1)))
    )

    marginal = likelihood(
        ((0, 1),),
        accuracy,
        gamma
    )

    expected = np.where(
        STATES[:, 0] == 1,
        accuracy,
        1-accuracy
    )

    marginal_accuracy_error = max(
        marginal_accuracy_error,
        float(np.max(abs(
            marginal-expected
        )))
    )

    # Under the all-valid state,
    # outcome 1 is a verification error.

    q = 1-accuracy

    joint_error = likelihood(
        ((0, 1), (1, 1)),
        accuracy,
        gamma
    )[0]

    actual_gamma = (
        joint_error-q*q
    )/(q*(1-q))

    error_correlation_error = max(
        error_correlation_error,
        abs(actual_gamma-gamma)
    )

zero = paired[
    paired.error_correlation == 0
]

tests = {
    "complete_design":
        bool(len(df) == 48600),

    "complete_paired_design":
        bool(len(paired) == 8100),

    "complete_selection_design":
        bool(len(selection) == 900),

    "unique_policy_records":
        bool(not df.duplicated(
            keys+["trial", "policy"]
        ).any()),

    "likelihood_normalisation":
        bool(normalisation_error < TOL),

    "marginal_accuracy_correct":
        bool(marginal_accuracy_error < TOL),

    "error_correlation_correct":
        bool(error_correlation_error < TOL),

    "finite_losses":
        bool(np.isfinite(df.total_loss).all()),

    "loss_decomposition":
        bool(np.allclose(
            df.total_loss,
            df.decision_loss
            +df.verification_cost
        )),

    "verification_budget":
        bool(
            df.expected_checks.min() >= -TOL
            and
            df.expected_checks.max()
            <= BUDGET+TOL
        ),

    "valid_brier_scores":
        bool(
            df.brier_score.min() >= -TOL
            and
            df.brier_score.max() <= 1+TOL
        ),

    "independent_error_negative_control":
        bool(np.allclose(
            zero.correctly_specified,
            zero.independence_assumption
        )),

    "single_robust_policy_across_models":
        bool(
            selection.unique_choices.max() == 1
        ),

    "robust_safeguard_satisfied":
        bool(
            selection.worst_excess.max() <= TOL
        ),

    "robust_non_degradation":
        bool(np.all(
            paired.VAMP_R
            <=paired.no_verification+TOL
        ))
}

# Figure 1: Expected loss across
# verifier-error correlation.

g = summary[
    (summary.correlation == 0.5)
    &(summary.accuracy == 0.8)
]

fig, ax = plt.subplots(figsize=(9, 5))

for policy in POLICIES:

    z = g[g.policy == policy]

    ax.plot(
        z.error_correlation,
        z.mean_total_loss,
        marker="o",
        label=policy
    )

ax.set_xlabel("Verifier error correlation")
ax.set_ylabel("Expected total loss")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"correlated_error_comparison.png",
    dpi=600
)

plt.close(fig)

# Figure 2: Harmful verification
# under low reliability.

g = harmful[
    (harmful.accuracy == 0.6)
    &(harmful.correlation == 0.5)
]

pivot = g.pivot(
    index="error_correlation",
    columns="policy",
    values="harmful_rate"
)

ax = (100*pivot).plot(
    kind="bar",
    figsize=(10, 5)
)

ax.set_xlabel("Verifier error correlation")
ax.set_ylabel("Harmful scenarios (%)")
ax.legend(fontsize=8)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUT/"harmful_verification.png",
    dpi=600
)

plt.close()

# Figure 3: Robust policy trade-off.

g = summary[
    summary.correlation == 0.5
]

fig, ax = plt.subplots(figsize=(9, 5))

for policy in [
    "correctly_specified",
    "VAMP_BMA",
    "VAMP_R",
    "no_verification"
]:

    z = g[g.policy == policy]

    ax.scatter(
        z.mean_checks,
        z.mean_total_loss,
        label=policy,
        alpha=0.8
    )

ax.set_xlabel("Expected verification checks")
ax.set_ylabel("Expected total loss")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"robust_cost_loss_tradeoff.png",
    dpi=600
)

plt.close(fig)

report = {
    "experiment": "V-E01.5B",
    "seed": SEED,
    "unique_scenarios": TRIALS,
    "scenario_condition_pairs": len(paired),
    "policy_evaluations": len(df),
    "robust_selection_cases": len(selection),
    "uncertainty_models": M,
    "verification_budget": BUDGET,
    "planning_horizon": HORIZON,
    "robust_fallback_cases": int(
        (selection.robust_choice == "NO").sum()
    ),
    "robust_harmful_cases": int(
        paired.VAMP_R_harmful.sum()
    ),
    "BMA_harmful_cases": int(
        paired.VAMP_BMA_harmful.sum()
    ),
    "overconfident_harmful_cases": int(
        paired.overconfident_harmful.sum()
    ),
    "robust_worst_excess_loss":
        float(selection.worst_excess.max()),
    "likelihood_normalisation_error":
        normalisation_error,
    "marginal_accuracy_error":
        marginal_accuracy_error,
    "error_correlation_error":
        error_correlation_error,
    "elapsed_seconds":
        time.perf_counter()-start,
    "tests": tests,
    "passed": sum(tests.values()),
    "failed": len(tests)-sum(tests.values())
}

(OUT/"summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("-"*70)
print("CONDITION COMPARISON")

print(
    comparison.round(6).to_string(index=False)
)

print("-"*70)
print("ROBUST SELECTION SUMMARY")

print(
    selection_summary.to_string(index=False)
)

print("-"*70)
print("VALIDATION")

for name, passed in tests.items():

    print(
        f"{name:45s} "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("-"*70)
print(json.dumps(report, indent=2))
print("Outputs:", OUT.resolve())

if not all(tests.values()):
    raise SystemExit("E01.5B VALIDATION FAILED")

print("E01.5B: ALL VALIDATION TESTS PASSED")
