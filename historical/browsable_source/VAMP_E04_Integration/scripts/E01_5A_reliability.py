import json
import time
from pathlib import Path
from itertools import product
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("V1/results/E01_5A")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261212
N = 5
TRIALS = 300
BUDGET = 3
HORIZON = 2
TOL = 1e-8

CORRELATIONS = [0.0, 0.5, 1.0]

CONDITIONS = {
    "high_reliability": (0.95, 0.95),
    "moderate_reliability": (0.80, 0.80),
    "false_negative_prone": (0.60, 0.95),
    "false_positive_prone": (0.95, 0.60),
    "low_reliability": (0.60, 0.60)
}

POLICIES = [
    "no_verification",
    "correctly_specified",
    "overconfident",
    "underconfident",
    "symmetric_approximation",
    "uncertainty_aware"
]

STATES = np.array(
    list(product([0, 1], repeat=N))
)

ACTIONS = STATES.copy()

rng = np.random.default_rng(SEED)

def make_prior(p, rho):

    independent = np.prod(
        np.where(STATES == 1, p, 1-p),
        axis=1
    )

    shared = np.zeros(len(STATES))
    shared[0] = 1-p
    shared[-1] = p

    return (
        (1-rho)*independent
        + rho*shared
    )

def make_kernel(sensitivity, specificity):

    kernels = []

    for i in range(N):

        positive = np.where(
            STATES[:, i] == 1,
            sensitivity,
            1-specificity
        )

        kernels.append(
            np.vstack([
                1-positive,
                positive
            ])
        )

    return np.asarray(kernels)

def analyse(
    p, rho, stale, repair, costs,
    sensitivity, specificity
):

    prior = make_prior(p, rho)

    true_kernel = make_kernel(
        sensitivity, specificity
    )

    loss = np.asarray([
        np.sum(
            a*repair
            + (1-a)*STATES*stale,
            axis=1
        )
        for a in ACTIONS
    ])

    @lru_cache(None)
    def true_joint(history):

        b = prior.copy()

        for i, y in history:
            b *= true_kernel[i, y]

        return b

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

    def evaluate_policy(policy):

        if policy == "correctly_specified":

            models = [
                (sensitivity, specificity)
            ]

        elif policy == "overconfident":

            models = [(0.99, 0.99)]

        elif policy == "underconfident":

            models = [(0.55, 0.55)]

        elif policy == "symmetric_approximation":

            mean = (
                sensitivity+specificity
            )/2

            models = [(mean, mean)]

        elif policy == "uncertainty_aware":

            models = list(product(
                [0.60, 0.80, 0.95],
                repeat=2
            ))

        else:

            models = [(0.80, 0.80)]

        kernels = [
            make_kernel(se, sp)
            for se, sp in models
        ]

        @lru_cache(None)
        def assumed_joint(history):

            mixture = np.zeros(len(STATES))

            for kernel in kernels:

                b = prior.copy()

                for i, y in history:
                    b *= kernel[i, y]

                mixture += b/len(kernels)

            return mixture

        @lru_cache(None)
        def assumed_risk(history):

            b = assumed_joint(history)

            return float(
                np.min(loss @ b)/b.sum()
            )

        @lru_cache(None)
        def plan(history, depth):

            best = assumed_risk(history)
            choice = -1

            if depth == 0:
                return best, choice

            current_mass = (
                assumed_joint(history).sum()
            )

            for i in remaining(history):

                value = float(costs[i])

                for y in [0, 1]:

                    new = extend(
                        history, i, y
                    )

                    probability = (
                        assumed_joint(new).sum()
                        / current_mass
                    )

                    value += (
                        probability
                        * plan(new, depth-1)[0]
                    )

                if value < best-TOL:

                    best = value
                    choice = i

            return best, choice

        def terminal_metrics(history):

            assumed = assumed_joint(history)
            actual = true_joint(history)

            assumed = assumed / assumed.sum()
            actual = actual/actual.sum()

            action_index = int(
                np.argmin(loss @ assumed)
            )

            action = ACTIONS[action_index]

            decision_loss = float(
                loss[action_index] @ actual
            )

            stale_probability = (
                actual @ STATES
            )

            stale_reuse = float(
                np.sum(
                    (1-action)*stale_probability
                )
            )

            unnecessary_repair = float(
                np.sum(
                    action*(1-stale_probability)
                )
            )

            assumed_probability = (
                assumed @ STATES
            )

            brier = float(np.mean(
                stale_probability
                *(1-assumed_probability)**2
                +(1-stale_probability)
                *assumed_probability**2
            ))

            return np.array([
                decision_loss,
                0.0,
                0.0,
                stale_reuse,
                unnecessary_repair,
                brier
            ])

        @lru_cache(None)
        def run(history, budget):

            if (
                budget == 0
                or policy == "no_verification"
            ):

                return terminal_metrics(
                    history
                )

            _, i = plan(
                history,
                min(HORIZON, budget)
            )

            if i == -1:

                return terminal_metrics(
                    history
                )

            result = np.zeros(6)

            current_mass = (
                true_joint(history).sum()
            )

            for y in [0, 1]:

                new = extend(history, i, y)

                probability = (
                    true_joint(new).sum()
                    / current_mass
                )

                result += (
                    probability
                    * run(new, budget-1)
                )

            result[1] += costs[i]
            result[2] += 1

            return result

        result = run((), BUDGET)

        return {
            "policy": policy,
            "decision_loss": result[0],
            "verification_cost": result[1],
            "total_loss": result[0]+result[1],
            "expected_checks": result[2],
            "expected_stale_reuse": result[3],
            "expected_unnecessary_repair":
                result[4],
            "brier_score": result[5]
        }

    return [
        evaluate_policy(policy)
        for policy in POLICIES
    ]

print("="*70)
print("VAMP V1 - E01.5A VERIFIER RELIABILITY")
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

for condition, (se, sp) in CONDITIONS.items():

    for rho in CORRELATIONS:

        for trial, s in enumerate(scenarios):

            results = analyse(
                s["p"],
                rho,
                s["stale"],
                s["repair"],
                s["costs"],
                se,
                sp
            )

            for result in results:

                result["trial"] = trial
                result["condition"] = condition
                result["correlation"] = rho
                result["sensitivity"] = se
                result["specificity"] = sp

                rows.append(result)

        print(
            f"{condition:25s} "
            f"rho={rho:.2f} "
            f"completed={TRIALS}"
        )

df = pd.DataFrame(rows)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

summary = df.groupby(
    ["condition", "correlation", "policy"]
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
    index=[
        "condition",
        "correlation",
        "trial"
    ],
    columns="policy",
    values="total_loss"
).reset_index()

for policy in POLICIES:

    paired[policy+"_excess_loss"] = (
        paired[policy]
        -paired.correctly_specified
    )

    paired[policy+"_harmful"] = (
        paired[policy]
        >paired.no_verification+TOL
    )

paired["uncertainty_vs_overconfident"] = (
    paired.overconfident
    -paired.uncertainty_aware
)

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

comparison = paired.groupby(
    ["condition", "correlation"]
)[POLICIES].mean().reset_index()

comparison.to_csv(
    OUT/"condition_comparison.csv",
    index=False
)

harmful = []

for (condition, rho), group in paired.groupby(
    ["condition", "correlation"]
):

    for policy in POLICIES:

        harmful.append({
            "condition": condition,
            "correlation": rho,
            "policy": policy,
            "harmful_verification_rate":
                group[policy+"_harmful"].mean(),
            "mean_excess_loss":
                group[
                    policy+"_excess_loss"
                ].mean()
        })

harmful = pd.DataFrame(harmful)

harmful.to_csv(
    OUT/"harmful_verification.csv",
    index=False
)

boot_rng = np.random.default_rng(SEED+1)
bootstrap = []

for (condition, rho), group in paired.groupby(
    ["condition", "correlation"]
):

    indices = boot_rng.integers(
        0, len(group),
        size=(2000, len(group))
    )

    metrics = [
        p+"_excess_loss"
        for p in POLICIES
        if p != "correctly_specified"
    ]

    metrics.append(
        "uncertainty_vs_overconfident"
    )

    for metric in metrics:

        values = group[metric].to_numpy()

        samples = values[indices].mean(axis=1)

        bootstrap.append({
            "condition": condition,
            "correlation": rho,
            "metric": metric,
            "mean": values.mean(),
            "ci_lower": np.quantile(
                samples, 0.025
            ),
            "ci_upper": np.quantile(
                samples, 0.975
            )
        })

pd.DataFrame(bootstrap).to_csv(
    OUT/"paired_bootstrap.csv",
    index=False
)

symmetric = paired[
    paired.condition.isin([
        "high_reliability",
        "moderate_reliability",
        "low_reliability"
    ])
]

tests = {
    "complete_design":
        bool(len(df) == 27000),

    "complete_paired_design":
        bool(len(paired) == 4500),

    "unique_policy_records":
        bool(not df.duplicated([
            "condition",
            "correlation",
            "trial",
            "policy"
        ]).any()),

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
            and df.expected_checks.max()
            <= BUDGET+TOL
        ),

    "nonnegative_costs":
        bool(
            df.verification_cost.min() >= -TOL
        ),

    "valid_brier_scores":
        bool(
            df.brier_score.min() >= -TOL
            and df.brier_score.max() <= 1+TOL
        ),

    "valid_stale_reuse":
        bool(
            df.expected_stale_reuse.min() >= -TOL
            and df.expected_stale_reuse.max()
            <= N+TOL
        ),

    "valid_unnecessary_repair":
        bool(
            df.expected_unnecessary_repair.min()
            >= -TOL
            and
            df.expected_unnecessary_repair.max()
            <= N+TOL
        ),

    "symmetric_model_equivalence":
        bool(np.allclose(
            symmetric.correctly_specified,
            symmetric.symmetric_approximation
        )),

    "no_check_cost_zero":
        bool(np.allclose(
            df.loc[
                df.policy == "no_verification",
                "verification_cost"
            ],
            0
        ))
}

# Figure 1: Reliability misspecification

g = summary[
    summary.correlation == 0.5
]

pivot = g.pivot(
    index="condition",
    columns="policy",
    values="mean_total_loss"
)

pivot = pivot.reindex(
    list(CONDITIONS.keys())
)

ax = pivot.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_ylabel("Expected total loss")
ax.set_xlabel("Verifier reliability condition")
ax.legend(fontsize=8)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"reliability_comparison.png",
    dpi=600
)

plt.close()

# Figure 2: Harmful verification

g = harmful[
    harmful.correlation == 0.5
]

pivot = g.pivot(
    index="condition",
    columns="policy",
    values="harmful_verification_rate"
)

ax = (100*pivot).plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_ylabel(
    "Scenarios worse than no verification (%)"
)

ax.set_xlabel("Verifier reliability condition")
ax.legend(fontsize=8)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"harmful_verification.png",
    dpi=600
)

plt.close()

# Figure 3: Posterior probability accuracy

g = summary[
    summary.correlation == 0.5
]

pivot = g.pivot(
    index="condition",
    columns="policy",
    values="mean_brier"
)

ax = pivot.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_ylabel("Expected Brier score")
ax.set_xlabel("Verifier reliability condition")
ax.legend(fontsize=8)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"posterior_brier_scores.png",
    dpi=600
)

plt.close()

report = {
    "experiment": "V-E01.5A",
    "seed": SEED,
    "unique_scenarios": TRIALS,
    "scenario_condition_pairs": len(paired),
    "policy_evaluations": len(df),
    "reliability_conditions": len(CONDITIONS),
    "correlation_levels": CORRELATIONS,
    "verification_budget": BUDGET,
    "planning_horizon": HORIZON,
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
    raise SystemExit("E01.5A VALIDATION FAILED")

print("E01.5A: ALL VALIDATION TESTS PASSED")

