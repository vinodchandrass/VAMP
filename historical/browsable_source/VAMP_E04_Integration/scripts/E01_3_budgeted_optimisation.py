import json
import time
from pathlib import Path
from itertools import product, combinations
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("V1/results/E01_3")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261212
N = 5
N_TRIALS = 200
CORRELATIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
BUDGETS = [1, 2, 3]
TOL = 1e-9

rng = np.random.default_rng(SEED)

STATES = np.array(
    list(product([0, 1], repeat=N)),
    dtype=int
)

ACTIONS = STATES.copy()

POLICIES = [
    "no_check",
    "random",
    "age_based",
    "independent_greedy",
    "independent_joint",
    "exact_nonadaptive",
    "dependency_greedy",
    "exact_adaptive"
]

def joint_prior(p, rho):
    independent = np.prod(
        np.where(STATES == 1, p, 1-p),
        axis=1
    )

    shared = np.zeros(len(STATES))
    shared[0] = 1-p
    shared[-1] = p

    return (1-rho)*independent + rho*shared

def make_loss(stale, repair):
    return np.asarray([
        np.sum(
            a*repair +
            (1-a)*STATES*stale,
            axis=1
        )
        for a in ACTIONS
    ])

def make_kernels(accuracy):
    kernels = []

    for i in range(N):
        positive = np.where(
            STATES[:, i] == 1,
            accuracy[i],
            1-accuracy[i]
        )

        kernels.append(
            np.vstack([1-positive, positive])
        )

    return np.asarray(kernels)

def solve_scenario(
    true_prior,
    independent_prior,
    loss,
    kernels,
    costs,
    ages,
    random_order,
    budget
):
    # History entries: (verified item, outcome).
    # Every history is represented canonically.

    @lru_cache(None)
    def likelihood(history):
        value = np.ones(len(STATES))

        for item, outcome in history:
            value = value * kernels[item, outcome]

        return value

    def extend(history, item, outcome):
        return tuple(sorted(
            history + ((item, outcome),)
        ))

    def available(history):
        used = {item for item, _ in history}
        return [i for i in range(N) if i not in used]

    @lru_cache(None)
    def posterior(history, model):
        prior = (
            true_prior
            if model == "joint"
            else independent_prior
        )

        joint = prior * likelihood(history)
        probability = joint.sum()

        if probability <= TOL:
            return prior.copy()

        return joint / probability

    @lru_cache(None)
    def terminal_action(history, model):
        b = posterior(history, model)
        return int(np.argmin(loss @ b))

    @lru_cache(None)
    def terminal_risk(history, model):
        b = posterior(history, model)
        return float(np.min(loss @ b))

    def outcome_probability(history, item, outcome):
        b = posterior(history, "joint")
        return float(kernels[item, outcome] @ b)

    @lru_cache(None)
    def greedy_choice(history, model):
        b = posterior(history, model)
        current_risk = terminal_risk(history, model)

        best_item = -1
        best_gain = 0.0

        for item in available(history):
            future_risk = 0.0

            for outcome in [0, 1]:
                joint = b * kernels[item, outcome]
                future_risk += np.min(loss @ joint)

            gain = (
                current_risk -
                future_risk -
                costs[item]
            )

            if gain > best_gain + TOL:
                best_gain = gain
                best_item = item

        return best_item

    @lru_cache(None)
    def exact_adaptive(history, remaining):
        best_value = terminal_risk(history, "joint")
        best_item = -1

        if remaining == 0:
            return best_value, best_item

        for item in available(history):
            value = float(costs[item])

            for outcome in [0, 1]:
                probability = outcome_probability(
                    history, item, outcome
                )

                if probability > 0:
                    new_history = extend(
                        history, item, outcome
                    )

                    future, _ = exact_adaptive(
                        new_history, remaining-1
                    )

                    value += probability * future

            if value < best_value - TOL:
                best_value = value
                best_item = item

        return best_value, best_item

    @lru_cache(None)
    def subset_risk(subset):
        expected_loss = float(
            sum(costs[i] for i in subset)
        )

        for outcomes in product(
            [0, 1], repeat=len(subset)
        ):
            history = tuple(zip(subset, outcomes))

            joint = (
                true_prior * likelihood(history)
            )

            expected_loss += np.min(loss @ joint)

        return expected_loss

    def exact_subset():
        best_subset = ()
        best_value = subset_risk(())

        for k in range(1, budget+1):
            for subset in combinations(range(N), k):
                value = subset_risk(subset)

                if value < best_value - TOL:
                    best_value = value
                    best_subset = subset

        return best_subset, best_value

    def evaluate_policy(
        selector,
        decision_model
    ):
        # Returns expected total loss, checks,
        # verification expenditure, terminal loss,
        # and number of invalid memories reused.

        @lru_cache(None)
        def recurse(history, remaining):
            item = (
                selector(history, remaining)
                if remaining > 0
                else -1
            )

            if item == -1:
                action = terminal_action(
                    history, decision_model
                )

                b = posterior(history, "joint")

                terminal_loss = float(
                    loss[action] @ b
                )

                invalid_reuse = np.sum(
                    (1-ACTIONS[action])*STATES,
                    axis=1
                )

                expected_invalid_reuse = float(
                    invalid_reuse @ b
                )

                return np.array([
                    terminal_loss,
                    0.0,
                    0.0,
                    terminal_loss,
                    expected_invalid_reuse
                ])

            result = np.array([
                costs[item],
                1.0,
                costs[item],
                0.0,
                0.0
            ])

            for outcome in [0, 1]:
                probability = outcome_probability(
                    history, item, outcome
                )

                if probability > 0:
                    result += probability * recurse(
                        extend(history, item, outcome),
                        remaining-1
                    )

            return result

        return recurse((), budget)

    def fixed_selector(order):
        def select(history, remaining):
            used = {item for item, _ in history}

            for item in order:
                if item not in used:
                    return int(item)

            return -1

        return select

    results = {}
    runtimes = {}

    def run(name, selector, decision_model):
        start = time.perf_counter()

        results[name] = evaluate_policy(
            selector, decision_model
        )

        runtimes[name] = (
            time.perf_counter()-start
        )*1000

    run(
        "no_check",
        lambda h, r: -1,
        "joint"
    )

    run(
        "random",
        fixed_selector(random_order[:budget]),
        "joint"
    )

    run(
        "age_based",
        fixed_selector(
            np.argsort(-ages)[:budget]
        ),
        "joint"
    )

    run(
        "independent_greedy",
        lambda h, r: greedy_choice(
            h, "independent"
        ),
        "independent"
    )

    run(
        "independent_joint",
        lambda h, r: greedy_choice(
            h, "independent"
        ),
        "joint"
    )

    start = time.perf_counter()
    subset, subset_value = exact_subset()
    planning_ms = (
        time.perf_counter()-start
    )*1000

    run(
        "exact_nonadaptive",
        fixed_selector(subset),
        "joint"
    )

    runtimes["exact_nonadaptive"] += planning_ms

    run(
        "dependency_greedy",
        lambda h, r: greedy_choice(h, "joint"),
        "joint"
    )

    start = time.perf_counter()
    exact_value, _ = exact_adaptive((), budget)
    planning_ms = (
        time.perf_counter()-start
    )*1000

    run(
        "exact_adaptive",
        lambda h, r: exact_adaptive(h, r)[1],
        "joint"
    )

    runtimes["exact_adaptive"] += planning_ms

    return (
        results,
        runtimes,
        exact_value,
        subset_value
    )

print("="*70)
print("VAMP V1 - E01.3 MULTI-CHECK OPTIMISATION")
print("="*70)

scenarios = []

for trial in range(N_TRIALS):
    scenarios.append({
        "p": rng.uniform(0.05, 0.45),
        "stale": rng.uniform(30, 150, N),
        "repair": rng.uniform(5, 35, N),
        "accuracy": rng.uniform(0.75, 0.99, N),
        "costs": rng.uniform(1, 12, N),
        "ages": rng.uniform(1, 100, N),
        "random_order": rng.permutation(N)
    })

rows = []
validation = []

start_all = time.perf_counter()

for rho in CORRELATIONS:
    for budget in BUDGETS:
        for trial, scenario in enumerate(scenarios):

            true_prior = joint_prior(
                scenario["p"], rho
            )

            independent_prior = joint_prior(
                scenario["p"], 0.0
            )

            loss = make_loss(
                scenario["stale"],
                scenario["repair"]
            )

            kernels = make_kernels(
                scenario["accuracy"]
            )

            results, runtimes, exact, subset = (
                solve_scenario(
                    true_prior,
                    independent_prior,
                    loss,
                    kernels,
                    scenario["costs"],
                    scenario["ages"],
                    scenario["random_order"],
                    budget
                )
            )

            validation.append({
                "trial": trial,
                "correlation": rho,
                "budget": budget,
                "adaptive_error": abs(
                    results["exact_adaptive"][0]-exact
                ),
                "nonadaptive_error": abs(
                    results["exact_nonadaptive"][0]-subset
                )
            })

            for policy, metrics in results.items():
                rows.append({
                    "trial": trial,
                    "correlation": rho,
                    "budget": budget,
                    "policy": policy,
                    "total_loss": metrics[0],
                    "expected_checks": metrics[1],
                    "verification_cost": metrics[2],
                    "terminal_loss": metrics[3],
                    "invalid_reuse": metrics[4],
                    "runtime_ms": runtimes[policy],
                    "optimality_gap": metrics[0]-exact
                })

        print(
            f"Correlation={rho:.2f} "
            f"Budget={budget} "
            f"Completed={N_TRIALS}"
        )

df = pd.DataFrame(rows)
vd = pd.DataFrame(validation)

df.to_csv(
    OUT/"trial_results.csv", index=False
)

vd.to_csv(
    OUT/"reference_validation.csv", index=False
)

summary = df.groupby([
    "correlation", "budget", "policy"
]).agg(
    total_loss=("total_loss", "mean"),
    expected_checks=("expected_checks", "mean"),
    verification_cost=("verification_cost", "mean"),
    terminal_loss=("terminal_loss", "mean"),
    invalid_reuse=("invalid_reuse", "mean"),
    optimality_gap=("optimality_gap", "mean"),
    runtime_ms=("runtime_ms", "median")
).reset_index()

summary.to_csv(
    OUT/"policy_summary.csv", index=False
)

wide = df.pivot(
    index=["trial", "correlation", "budget"],
    columns="policy",
    values="total_loss"
).reset_index()

wide["allocation_gain"] = (
    wide.independent_joint -
    wide.dependency_greedy
)

wide["inference_gain"] = (
    wide.independent_greedy -
    wide.independent_joint
)

wide["total_gain"] = (
    wide.independent_greedy -
    wide.dependency_greedy
)

wide["adaptive_value"] = (
    wide.exact_nonadaptive -
    wide.exact_adaptive
)

wide["greedy_regret"] = (
    wide.dependency_greedy -
    wide.exact_adaptive
)

wide.to_csv(
    OUT/"paired_policy_results.csv", index=False
)

bootstrap_rng = np.random.default_rng(SEED+1)
bootstrap_rows = []

for (rho, budget), group in wide.groupby([
    "correlation", "budget"
]):
    for baseline in [
        "independent_greedy",
        "independent_joint",
        "exact_nonadaptive",
        "exact_adaptive",
        "age_based",
        "random"
    ]:
        values = (
            group[baseline] -
            group.dependency_greedy
        ).to_numpy()

        samples = bootstrap_rng.choice(
            values,
            size=(2000, len(values)),
            replace=True
        ).mean(axis=1)

        bootstrap_rows.append({
            "correlation": rho,
            "budget": budget,
            "baseline": baseline,
            "mean_gain": values.mean(),
            "ci_lower": np.quantile(samples, 0.025),
            "ci_upper": np.quantile(samples, 0.975),
            "win_rate": np.mean(values > TOL),
            "tie_rate": np.mean(
                np.abs(values) <= TOL
            ),
            "loss_rate": np.mean(values < -TOL)
        })

pd.DataFrame(bootstrap_rows).to_csv(
    OUT/"paired_bootstrap.csv", index=False
)

# Validation checks

zero = wide[wide.correlation == 0]
one = wide[wide.budget == 1]

exact_rows = df[
    df.policy == "exact_adaptive"
]

exact_budget = exact_rows.pivot(
    index=["trial", "correlation"],
    columns="budget",
    values="total_loss"
)

tests = {
    "complete_experimental_design": bool(
        len(df) ==
        N_TRIALS*len(CORRELATIONS)*
        len(BUDGETS)*len(POLICIES)
    ),
    "adaptive_reference_agreement": bool(
        vd.adaptive_error.max() < TOL
    ),
    "nonadaptive_reference_agreement": bool(
        vd.nonadaptive_error.max() < TOL
    ),
    "exact_adaptive_lower_bound": bool(
        df.optimality_gap.min() >= -TOL
    ),
    "verification_budget_respected": bool(
        np.all(
            df.expected_checks <= df.budget+TOL
        )
    ),
    "cost_decomposition": bool(
        np.allclose(
            df.total_loss,
            df.terminal_loss +
            df.verification_cost,
            atol=TOL
        )
    ),
    "independence_negative_control": bool(
        np.allclose(
            zero.independent_greedy,
            zero.dependency_greedy,
            atol=TOL
        )
    ),
    "single_check_greedy_optimal": bool(
        np.allclose(
            one.dependency_greedy,
            one.exact_adaptive,
            atol=TOL
        )
    ),
    "single_check_adaptive_equivalence": bool(
        np.allclose(
            one.exact_nonadaptive,
            one.exact_adaptive,
            atol=TOL
        )
    ),
    "exact_budget_monotonicity": bool(
        np.all(
            exact_budget[2] <= exact_budget[1]+TOL
        ) and np.all(
            exact_budget[3] <= exact_budget[2]+TOL
        )
    ),
    "gain_decomposition": bool(
        np.allclose(
            wide.total_gain,
            wide.allocation_gain +
            wide.inference_gain,
            atol=TOL
        )
    )
}

# Figure 1: Policy comparison by budget.

for budget in BUDGETS:
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for policy in POLICIES:
        data = summary[
            (summary.budget == budget) &
            (summary.policy == policy)
        ]

        ax.plot(
            data.correlation,
            data.total_loss,
            marker="o",
            label=policy.replace("_", " ")
        )

    ax.set_xlabel("Pairwise validity correlation")
    ax.set_ylabel("Mean expected total loss")
    ax.set_title(f"Verification budget = {budget}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        OUT/f"policy_comparison_B{budget}.png",
        dpi=600
    )
    plt.close(fig)

# Figure 2: Greedy optimality gap.

fig, ax = plt.subplots(figsize=(8, 5))

for budget in BUDGETS:
    data = summary[
        (summary.budget == budget) &
        (summary.policy == "dependency_greedy")
    ]

    ax.plot(
        data.correlation,
        data.optimality_gap,
        marker="o",
        label=f"Budget {budget}"
    )

ax.set_xlabel("Pairwise validity correlation")
ax.set_ylabel("Mean greedy optimality gap")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(
    OUT/"greedy_optimality_gap.png", dpi=600
)
plt.close(fig)

# Figure 3: Value of adaptive verification.

adaptive = wide.groupby([
    "correlation", "budget"
]).adaptive_value.mean().reset_index()

fig, ax = plt.subplots(figsize=(8, 5))

for budget in BUDGETS:
    data = adaptive[adaptive.budget == budget]

    ax.plot(
        data.correlation,
        data.adaptive_value,
        marker="o",
        label=f"Budget {budget}"
    )

ax.set_xlabel("Pairwise validity correlation")
ax.set_ylabel("Mean value of adaptive verification")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(
    OUT/"adaptive_verification_value.png",
    dpi=600
)
plt.close(fig)

report = {
    "experiment": "V-E01.3",
    "seed": SEED,
    "memory_items": N,
    "joint_states": len(STATES),
    "unique_scenarios": N_TRIALS,
    "correlation_conditions": CORRELATIONS,
    "budgets": BUDGETS,
    "policies": len(POLICIES),
    "policy_evaluations": len(df),
    "elapsed_seconds": time.perf_counter()-start_all,
    "tests": tests,
    "passed": sum(tests.values()),
    "failed": len(tests)-sum(tests.values())
}

(OUT/"summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("-"*70)
print("AGGREGATED POLICY COMPARISON")

comparison = summary.pivot(
    index=["correlation", "budget"],
    columns="policy",
    values="total_loss"
)

print(comparison.round(4).to_string())

print("-"*70)
print("GREEDY OPTIMALITY GAP")

print(
    wide.groupby([
        "correlation", "budget"
    ]).greedy_regret.agg([
        "mean", "max"
    ]).round(6).to_string()
)

print("-"*70)

for name, passed in tests.items():
    print(
        f"{name:42s} "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("-"*70)
print(json.dumps(report, indent=2))
print("Outputs:", OUT.resolve())

if not all(tests.values()):
    raise SystemExit("E01.3 VALIDATION FAILED")

print("E01.3: ALL VALIDATION TESTS PASSED")
