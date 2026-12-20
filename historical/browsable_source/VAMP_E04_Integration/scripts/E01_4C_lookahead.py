import json
import time
from pathlib import Path
from itertools import product, combinations
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("V1/results/E01_4C")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261212
N = 5
TRIALS = 300
BUDGET = 3
TOL = 1e-8

CORRELATIONS = [0.0, 0.25, 0.5, 0.75, 1.0]

rng = np.random.default_rng(SEED)
cost_rng = np.random.default_rng(SEED+10)

STATES = np.array(
    list(product([0, 1], repeat=N))
)

ACTIONS = STATES.copy()

POLICIES = [
    "no_verification",
    "VAMP_G",
    "VAMP_L2",
    "exact_nonadaptive",
    "exact_adaptive"
]

def analyse(p, rho, stale, repair, accuracy, costs):

    independent = np.prod(
        np.where(STATES == 1, p, 1-p),
        axis=1
    )

    shared = np.zeros(len(STATES))
    shared[0] = 1-p
    shared[-1] = p

    prior = (
        (1-rho)*independent + rho*shared
    )

    loss = np.asarray([
        np.sum(
            a*repair +
            (1-a)*STATES*stale,
            axis=1
        )
        for a in ACTIONS
    ])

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

    kernels = np.asarray(kernels)

    @lru_cache(None)
    def joint(history):

        b = prior.copy()

        for i, y in history:
            b *= kernels[i, y]

        return b

    @lru_cache(None)
    def risk(history):

        b = joint(history)
        return float(np.min(loss @ b)/b.sum())

    def extend(history, i, y):

        return tuple(sorted(
            history+((i,y),)
        ))

    def remaining(history):

        checked = {i for i, y in history}

        return [
            i for i in range(N)
            if i not in checked
        ]

    def probability(history, i, y):

        new = extend(history, i, y)

        return float(
            joint(new).sum() /
            joint(history).sum()
        )

    @lru_cache(None)
    def plan(history, depth):

        best = risk(history)
        choice = -1

        if depth == 0:
            return best, choice

        for i in remaining(history):

            value = float(costs[i])

            for y in [0, 1]:

                new = extend(history, i, y)

                value += (
                    probability(history, i, y)
                    * plan(new, depth-1)[0]
                )

            if value < best-TOL:
                best = value
                choice = i

        return best, choice

    def evaluate(horizon):

        @lru_cache(None)
        def run(history, budget):

            current = risk(history)

            if budget == 0:
                return current, 0.0, 0.0

            _, i = plan(
                history,
                min(horizon, budget)
            )

            if i == -1:
                return current, 0.0, 0.0

            decision = 0.0
            verification = float(costs[i])
            checks = 1.0

            for y in [0, 1]:

                new = extend(history, i, y)

                prob = probability(
                    history, i, y
                )

                d, c, n = run(
                    new, budget-1
                )

                decision += prob*d
                verification += prob*c
                checks += prob*n

            return decision, verification, checks

        return run((), BUDGET)

    def nonadaptive():

        best = (risk(()), 0.0, 0.0)

        for size in range(1, BUDGET+1):

            for subset in combinations(
                range(N), size
            ):

                decision = 0.0

                for outcomes in product(
                    [0, 1], repeat=size
                ):

                    history = tuple(
                        zip(subset, outcomes)
                    )

                    decision += float(
                        np.min(
                            loss @ joint(history)
                        )
                    )

                verification = float(
                    costs[list(subset)].sum()
                )

                candidate = (
                    decision,
                    verification,
                    float(size)
                )

                if (
                    decision+verification
                    < best[0]+best[1]-TOL
                ):
                    best = candidate

        return best

    results = []

    for policy in POLICIES:

        plan.cache_clear()
        joint.cache_clear()
        risk.cache_clear()

        start = time.perf_counter()

        if policy == "no_verification":

            d, c, n = risk(()), 0.0, 0.0

        elif policy == "VAMP_G":

            d, c, n = evaluate(1)

        elif policy == "VAMP_L2":

            d, c, n = evaluate(2)

        elif policy == "exact_nonadaptive":

            d, c, n = nonadaptive()

        elif policy == "exact_adaptive":

            d, c, n = evaluate(BUDGET)

        elapsed = time.perf_counter()-start

        results.append({
            "policy": policy,
            "decision_loss": d,
            "verification_cost": c,
            "total_loss": d+c,
            "expected_checks": n,
            "planning_states":
                plan.cache_info().misses,
            "runtime_ms": 1000*elapsed
        })

    exact = next(
        r["total_loss"] for r in results
        if r["policy"] == "exact_adaptive"
    )

    dp_reference = plan((), BUDGET)[0]

    for r in results:

        r["optimality_gap"] = (
            r["total_loss"]-exact
        )

        r["reference_error"] = abs(
            exact-dp_reference
        )

    return results

print("="*70)
print("VAMP V1 - E01.4C LOOKAHEAD OPTIMISATION")
print("="*70)

scenarios = []

for trial in range(TRIALS):

    scenarios.append({
        "p": rng.uniform(0.05, 0.45),
        "stale": rng.uniform(30, 150, N),
        "repair": rng.uniform(5, 35, N),
        "accuracy": rng.uniform(0.75, 0.99, N),
        "costs": cost_rng.uniform(1, 12, N)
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
            s["accuracy"],
            s["costs"]
        )

        for result in results:

            result["trial"] = trial
            result["correlation"] = rho

            rows.append(result)

    print(
        f"Correlation={rho:.2f} "
        f"Completed={TRIALS}"
    )

df = pd.DataFrame(rows)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

summary = df.groupby(
    ["correlation", "policy"]
).agg(
    trials=("trial", "count"),
    mean_total_loss=("total_loss", "mean"),
    mean_decision_loss=("decision_loss", "mean"),
    mean_verification_cost=(
        "verification_cost", "mean"
    ),
    mean_expected_checks=(
        "expected_checks", "mean"
    ),
    mean_optimality_gap=(
        "optimality_gap", "mean"
    ),
    max_optimality_gap=(
        "optimality_gap", "max"
    ),
    mean_planning_states=(
        "planning_states", "mean"
    ),
    median_runtime_ms=("runtime_ms", "median")
).reset_index()

summary.to_csv(
    OUT/"policy_summary.csv",
    index=False
)

paired = df.pivot(
    index=["correlation", "trial"],
    columns="policy",
    values="total_loss"
).reset_index()

paired["lookahead_gain"] = (
    paired.VAMP_G-paired.VAMP_L2
)

paired["greedy_regret"] = (
    paired.VAMP_G-paired.exact_adaptive
)

paired["lookahead_regret"] = (
    paired.VAMP_L2-paired.exact_adaptive
)

paired["adaptive_gain"] = (
    paired.exact_nonadaptive
    -paired.exact_adaptive
)

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

failures = paired[
    paired.lookahead_gain < -TOL
]

failures.to_csv(
    OUT/"lookahead_regressions.csv",
    index=False
)

boot_rng = np.random.default_rng(SEED+1)

bootstrap = []

for rho, group in paired.groupby(
    "correlation"
):

    for metric in [
        "lookahead_gain",
        "greedy_regret",
        "lookahead_regret",
        "adaptive_gain"
    ]:

        values = group[metric].to_numpy()

        indices = boot_rng.integers(
            0, len(values),
            size=(2000, len(values))
        )

        samples = values[indices].mean(axis=1)

        bootstrap.append({
            "correlation": rho,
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
            "tie_rate":
                np.mean(abs(values) <= TOL),
            "negative_rate":
                np.mean(values < -TOL)
        })

pd.DataFrame(bootstrap).to_csv(
    OUT/"paired_bootstrap.csv",
    index=False
)

comparison = paired.groupby(
    "correlation"
).agg(
    greedy_loss=("VAMP_G", "mean"),
    lookahead_loss=("VAMP_L2", "mean"),
    nonadaptive_loss=(
        "exact_nonadaptive", "mean"
    ),
    exact_loss=("exact_adaptive", "mean"),
    lookahead_gain=("lookahead_gain", "mean"),
    greedy_regret=("greedy_regret", "mean"),
    lookahead_regret=(
        "lookahead_regret", "mean"
    ),
    adaptive_gain=("adaptive_gain", "mean")
).reset_index()

comparison["lookahead_reduction_pct"] = (
    100*comparison.lookahead_gain /
    comparison.greedy_loss
)

comparison.to_csv(
    OUT/"condition_comparison.csv",
    index=False
)

zero = paired[
    paired.correlation == 0
]

tests = {
    "complete_policy_design":
        bool(len(df) == TRIALS*5*5),

    "complete_paired_design":
        bool(len(paired) == TRIALS*5),

    "unique_policy_records":
        bool(not df.duplicated(
            ["correlation", "trial", "policy"]
        ).any()),

    "finite_losses":
        bool(np.isfinite(df.total_loss).all()),

    "loss_decomposition":
        bool(np.allclose(
            df.total_loss,
            df.decision_loss+df.verification_cost
        )),

    "verification_budget":
        bool(
            df.expected_checks.min() >= -TOL
            and df.expected_checks.max()
            <= BUDGET+TOL
        ),

    "exact_reference_consistency":
        bool(df.reference_error.max() < TOL),

    "exact_dominates_all_policies":
        bool(df.optimality_gap.min() >= -TOL),

    "exact_dominates_nonadaptive":
        bool(paired.adaptive_gain.min() >= -TOL),

    "greedy_no_worse_than_no_check":
        bool(np.all(
            paired.VAMP_G
            <= paired.no_verification+TOL
        )),

    "independence_negative_control":
        bool(
            zero.greedy_regret.abs().max() < TOL
            and
            zero.lookahead_regret.abs().max() < TOL
        )
}

fig, ax = plt.subplots(figsize=(8, 5))

for policy in POLICIES:

    g = summary[summary.policy == policy]

    ax.plot(
        g.correlation,
        g.mean_total_loss,
        marker="o",
        label=policy
    )

ax.set_xlabel("Pairwise validity correlation")
ax.set_ylabel("Expected total loss")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"policy_comparison.png",
    dpi=600
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    comparison.correlation,
    comparison.greedy_regret,
    marker="o",
    label="VAMP-G"
)

ax.plot(
    comparison.correlation,
    comparison.lookahead_regret,
    marker="s",
    label="VAMP-L2"
)

ax.set_xlabel("Pairwise validity correlation")
ax.set_ylabel("Regret relative to exact policy")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"optimality_regret.png",
    dpi=600
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))

for policy in [
    "VAMP_G",
    "VAMP_L2",
    "exact_adaptive"
]:

    g = summary[summary.policy == policy]

    ax.plot(
        g.correlation,
        g.mean_planning_states,
        marker="o",
        label=policy
    )

ax.set_xlabel("Pairwise validity correlation")
ax.set_ylabel("Mean cached planning states")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"planning_complexity.png",
    dpi=600
)

plt.close(fig)

report = {
    "experiment": "V-E01.4C",
    "seed": SEED,
    "unique_scenarios": TRIALS,
    "scenario_condition_pairs": len(paired),
    "policy_evaluations": len(df),
    "verification_budget": BUDGET,
    "lookahead_wins": int(
        (paired.lookahead_gain > TOL).sum()
    ),
    "lookahead_ties": int(
        (paired.lookahead_gain.abs()
         <= TOL).sum()
    ),
    "lookahead_regressions": len(failures),
    "maximum_reference_error":
        float(df.reference_error.max()),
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
    raise SystemExit("E01.4C VALIDATION FAILED")

print("E01.4C: ALL VALIDATION TESTS PASSED")
