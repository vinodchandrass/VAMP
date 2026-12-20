import json
import time
from pathlib import Path
from itertools import product, combinations
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("V1/results/E01_4B")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261212
N = 5
TRIALS = 300
TOL = 1e-9
CORRELATIONS = [0.0, 0.25, 0.5, 0.75, 1.0]

rng = np.random.default_rng(SEED)

STATES = np.array(
    list(product([0, 1], repeat=N))
)

ACTIONS = STATES.copy()

def analyse(p, rho, stale, repair, accuracy):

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
    def unnormalised(history):
        b = prior.copy()

        for i, y in history:
            b *= kernels[i, y]

        return b

    @lru_cache(None)
    def posterior(history):
        b = unnormalised(history)
        return b/b.sum()

    @lru_cache(None)
    def subset_risk(subset):
        result = 0.0

        for outcomes in product(
            [0, 1], repeat=len(subset)
        ):
            history = tuple(
                zip(subset, outcomes)
            )

            result += np.min(
                loss @ unnormalised(history)
            )

        return float(result)

    @lru_cache(None)
    def marginal(history, item):

        b = posterior(history)

        current = np.min(loss @ b)

        future = sum(
            np.min(
                loss @ (b*kernels[item, y])
            )
            for y in [0, 1]
        )

        return float(current-future)

    ordinary_tests = 0
    ordinary_violations = 0
    ordinary_max = 0.0

    adaptive_tests = 0
    adaptive_violations = 0
    adaptive_max = 0.0

    minimum_marginal = float("inf")

    # Ordinary submodularity:
    # Compare adjacent subsets A and A+j.

    for size in range(N-1):

        for A in combinations(range(N), size):

            remaining = [
                i for i in range(N)
                if i not in A
            ]

            for i in remaining:
                for j in remaining:

                    if i == j:
                        continue

                    Ai = tuple(sorted(A+(i,)))
                    Aj = tuple(sorted(A+(j,)))
                    Aij = tuple(sorted(A+(i,j)))

                    delta1 = (
                        subset_risk(A)
                        - subset_risk(Ai)
                    )

                    delta2 = (
                        subset_risk(Aj)
                        - subset_risk(Aij)
                    )

                    minimum_marginal = min(
                        minimum_marginal,
                        delta1,
                        delta2
                    )

                    violation = delta2-delta1

                    ordinary_tests += 1

                    if violation > TOL:
                        ordinary_violations += 1

                        ordinary_max = max(
                            ordinary_max,
                            violation
                        )

    # Adaptive submodularity:
    # Histories up to a three-check budget.

    for size in range(2):

        for subset in combinations(
            range(N), size
        ):

            for outcomes in product(
                [0, 1], repeat=size
            ):

                history = tuple(
                    zip(subset, outcomes)
                )

                remaining = [
                    i for i in range(N)
                    if i not in subset
                ]

                for j in remaining:
                    for y in [0, 1]:

                        extended = tuple(sorted(
                            history+((j,y),)
                        ))

                        for i in remaining:

                            if i == j:
                                continue

                            delta1 = marginal(
                                history, i
                            )

                            delta2 = marginal(
                                extended, i
                            )

                            minimum_marginal = min(
                                minimum_marginal,
                                delta1,
                                delta2
                            )

                            violation = (
                                delta2-delta1
                            )

                            adaptive_tests += 1

                            if violation > TOL:

                                adaptive_violations += 1

                                adaptive_max = max(
                                    adaptive_max,
                                    violation
                                )

    return {
        "ordinary_tests": ordinary_tests,
        "ordinary_violations":
            ordinary_violations,
        "ordinary_max_violation":
            ordinary_max,
        "adaptive_tests": adaptive_tests,
        "adaptive_violations":
            adaptive_violations,
        "adaptive_max_violation":
            adaptive_max,
        "minimum_marginal":
            minimum_marginal
    }

print("="*70)
print("VAMP V1 - E01.4B SUBMODULARITY ANALYSIS")
print("="*70)

scenarios = []

for trial in range(TRIALS):

    scenarios.append({
        "p": rng.uniform(0.05, 0.45),
        "stale": rng.uniform(30, 150, N),
        "repair": rng.uniform(5, 35, N),
        "accuracy": rng.uniform(0.75, 0.99, N)
    })

rows = []
start = time.perf_counter()

for rho in CORRELATIONS:

    for trial, s in enumerate(scenarios):

        result = analyse(
            s["p"],
            rho,
            s["stale"],
            s["repair"],
            s["accuracy"]
        )

        result["trial"] = trial
        result["correlation"] = rho

        rows.append(result)

    print(
        f"Correlation={rho:.2f} "
        f"Completed={TRIALS}"
    )

df = pd.DataFrame(rows)

df["ordinary_violation_rate"] = (
    df.ordinary_violations /
    df.ordinary_tests
)

df["adaptive_violation_rate"] = (
    df.adaptive_violations /
    df.adaptive_tests
)

df["ordinary_failure"] = (
    df.ordinary_violations > 0
)

df["adaptive_failure"] = (
    df.adaptive_violations > 0
)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

summary = df.groupby("correlation").agg(
    trials=("trial", "count"),
    ordinary_tests=("ordinary_tests", "sum"),
    ordinary_violations=(
        "ordinary_violations", "sum"
    ),
    adaptive_tests=("adaptive_tests", "sum"),
    adaptive_violations=(
        "adaptive_violations", "sum"
    ),
    ordinary_violation_rate=(
        "ordinary_violation_rate", "mean"
    ),
    adaptive_violation_rate=(
        "adaptive_violation_rate", "mean"
    ),
    ordinary_failure_rate=(
        "ordinary_failure", "mean"
    ),
    adaptive_failure_rate=(
        "adaptive_failure", "mean"
    ),
    ordinary_max_violation=(
        "ordinary_max_violation", "max"
    ),
    adaptive_max_violation=(
        "adaptive_max_violation", "max"
    )
).reset_index()

summary.to_csv(
    OUT/"condition_summary.csv",
    index=False
)

# Bootstrap over unique scenarios within
# each correlation condition.

boot_rng = np.random.default_rng(SEED+1)
bootstrap = []

for rho, group in df.groupby("correlation"):

    for metric in [
        "ordinary_violation_rate",
        "adaptive_violation_rate",
        "ordinary_failure",
        "adaptive_failure"
    ]:

        values = group[metric].to_numpy(
            dtype=float
        )

        samples = boot_rng.choice(
            values,
            size=(2000, len(values)),
            replace=True
        ).mean(axis=1)

        bootstrap.append({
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
    OUT/"bootstrap_intervals.csv",
    index=False
)

zero = df[df.correlation == 0]

tests = {
    "complete_design":
        bool(len(df) == TRIALS*5),

    "ordinary_comparison_count":
        bool(df.ordinary_tests.sum() == 240000),

    "adaptive_comparison_count":
        bool(df.adaptive_tests.sum() == 420000),

    "nonnegative_gross_information_value":
        bool(df.minimum_marginal.min() >= -TOL),

    "independent_ordinary_negative_control":
        bool(zero.ordinary_violations.sum() == 0),

    "independent_adaptive_negative_control":
        bool(zero.adaptive_violations.sum() == 0),

    "ordinary_violation_counts_valid":
        bool(np.all(
            df.ordinary_violations
            <= df.ordinary_tests
        )),

    "adaptive_violation_counts_valid":
        bool(np.all(
            df.adaptive_violations
            <= df.adaptive_tests
        ))
}

# Figure 1: Fraction of comparisons violating
# diminishing returns.

fig, ax = plt.subplots(figsize=(8, 5))

for col, label in [
    ("ordinary_violation_rate", "Ordinary"),
    ("adaptive_violation_rate", "Adaptive")
]:

    ax.plot(
        summary.correlation,
        100*summary[col],
        marker="o",
        label=label
    )

ax.set_xlabel("Pairwise validity correlation")
ax.set_ylabel("Violating comparisons (%)")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"violation_rates.png",
    dpi=600
)

plt.close(fig)

# Figure 2: Fraction of scenarios with
# at least one violation.

fig, ax = plt.subplots(figsize=(8, 5))

for col, label in [
    ("ordinary_failure_rate", "Ordinary"),
    ("adaptive_failure_rate", "Adaptive")
]:

    ax.plot(
        summary.correlation,
        100*summary[col],
        marker="o",
        label=label
    )

ax.set_xlabel("Pairwise validity correlation")
ax.set_ylabel("Scenarios with violations (%)")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"scenario_failure_rates.png",
    dpi=600
)

plt.close(fig)

report = {
    "experiment": "V-E01.4B",
    "seed": SEED,
    "unique_scenarios": TRIALS,
    "scenario_condition_pairs": len(df),
    "ordinary_tests":
        int(df.ordinary_tests.sum()),
    "ordinary_violations":
        int(df.ordinary_violations.sum()),
    "adaptive_tests":
        int(df.adaptive_tests.sum()),
    "adaptive_violations":
        int(df.adaptive_violations.sum()),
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
print("CONDITION SUMMARY")
print(summary.round(6).to_string(index=False))

print("-"*70)

for name, passed in tests.items():

    print(
        f"{name:45s} "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("-"*70)
print(json.dumps(report, indent=2))
print("Outputs:", OUT.resolve())

if not all(tests.values()):
    raise SystemExit("E01.4B VALIDATION FAILED")

print("E01.4B: ALL VALIDATION TESTS PASSED")


