import json
import time
from pathlib import Path
from itertools import product
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import beta

OUT = Path("V1/results/E01_6")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261212
N = 5
TRIALS = 200
BUDGET = 3
HORIZON = 2
TOL = 1e-8

CORRELATIONS = [
    0.0, 0.25, 0.5, 0.75, 1.0
]

SAMPLE_SIZES = [20, 100, 500]

SHIFTS = [
    "stationary",
    "dependency_shift",
    "reliability_shift"
]

POLICIES = [
    "no_verification",
    "independent",
    "estimated",
    "shrinkage",
    "VAMP_BMA",
    "VAMP_AR",
    "informed_reference"
]

STATES = np.array(
    list(product([0, 1], repeat=N))
)

ACTIONS = STATES.copy()

rng = np.random.default_rng(SEED)

def prior_model(p, rho):

    p = float(np.clip(
        p, 0.001, 0.999
    ))

    rho = float(np.clip(
        rho, 0, 1
    ))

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

def sample_states(p, rho, n, generator):

    x = generator.binomial(
        1, p, size=(n, N)
    )

    shared = (
        generator.random(n) < rho
    )

    values = generator.binomial(
        1, p, size=n
    )

    x[shared] = values[
        shared, None
    ]

    return x

def estimate_parameters(x):

    p = float(np.clip(
        x.mean(),
        0.001,
        0.999
    ))

    counts = x.sum(axis=1)

    joint_positive = np.mean(
        counts*(counts-1)
        /(N*(N-1))
    )

    rho = (
        joint_positive-p*p
    )/(p*(1-p))

    return p, float(
        np.clip(rho, 0, 1)
    )

def fit_history(
    x, verified, generator
):

    n = len(x)

    p_hat, rho_hat = (
        estimate_parameters(x)
    )

    correct = int(
        (x == verified).sum()
    )

    total = x.size

    alpha = correct+1
    beta_param = total-correct+1

    accuracy_hat = float(
        alpha/(alpha+beta_param)
    )

    accuracy_interval = beta.ppf(
        [0.025, 0.975],
        alpha,
        beta_param
    )

    # Cluster bootstrap:
    # resample complete memory snapshots.

    draws = []

    for _ in range(200):

        indices = generator.integers(
            0, n, size=n
        )

        draws.append(
            estimate_parameters(
                x[indices]
            )
        )

    draws = np.asarray(draws)

    rho_interval = np.quantile(
        draws[:, 1],
        [0.025, 0.975]
    )

    # Fixed regularisation strength,
    # not tuned on evaluation results.

    shrinkage_weight = n/(n+50)

    rho_shrink = (
        shrinkage_weight*rho_hat
    )

    rho_grid = np.unique(
        np.clip(
            [
                rho_interval[0],
                rho_hat,
                rho_interval[1]
            ],
            0, 1
        )
    )

    accuracy_grid = np.unique(
        np.clip(
            [
                accuracy_interval[0],
                accuracy_hat,
                accuracy_interval[1]
            ],
            0.501, 0.999
        )
    )

    # Finite uncertainty grid.
    # The same grid is used for BMA
    # and adaptive robust selection.

    models = [
        (p_hat, float(r), float(a))
        for r, a in product(
            rho_grid,
            accuracy_grid
        )
    ]

    return {
        "p_hat": p_hat,
        "rho_hat": rho_hat,
        "rho_shrink": rho_shrink,
        "accuracy_hat": accuracy_hat,
        "rho_lower":
            float(rho_interval[0]),
        "rho_upper":
            float(rho_interval[1]),
        "accuracy_lower":
            float(accuracy_interval[0]),
        "accuracy_upper":
            float(accuracy_interval[1]),
        "models": models
    }

def analyse(
    true_p,
    true_rho,
    true_accuracy,
    stale,
    repair,
    costs,
    fit
):

    true_model = (
        true_p,
        true_rho,
        true_accuracy
    )

    independent_model = (
        fit["p_hat"],
        0.0,
        fit["accuracy_hat"]
    )

    estimated_model = (
        fit["p_hat"],
        fit["rho_hat"],
        fit["accuracy_hat"]
    )

    shrinkage_model = (
        fit["p_hat"],
        fit["rho_shrink"],
        fit["accuracy_hat"]
    )

    uncertainty_models = tuple(
        fit["models"]
    )

    # First model is used only
    # for held-out evaluation.

    evaluation_models = (
        (true_model,)
        +uncertainty_models
    )

    loss = np.asarray([
        np.sum(
            a*repair
            +(1-a)*STATES*stale,
            axis=1
        )
        for a in ACTIONS
    ])

    @lru_cache(None)
    def joint(history, model):

        p, rho, accuracy = model

        b = prior_model(p, rho)

        for i, y in history:

            b *= np.where(
                STATES[:, i] == y,
                accuracy,
                1-accuracy
            )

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

    @lru_cache(None)
    def assumed_joint(history, models):

        return np.mean(
            [
                joint(history, m)
                for m in models
            ],
            axis=0
        )

    @lru_cache(None)
    def risk(history, models):

        b = assumed_joint(
            history, models
        )

        return float(
            np.min(loss @ b)/b.sum()
        )

    @lru_cache(None)
    def plan(history, depth, models):

        best = risk(history, models)
        choice = -1

        if depth == 0:
            return best, choice

        mass = assumed_joint(
            history, models
        ).sum()

        for i in remaining(history):

            value = float(costs[i])

            for y in [0, 1]:

                new = extend(
                    history, i, y
                )

                prob = (
                    assumed_joint(
                        new, models
                    ).sum()/mass
                )

                value += (
                    prob
                    *plan(
                        new,
                        depth-1,
                        models
                    )[0]
                )

            if value < best-TOL:

                best = value
                choice = i

        return best, choice

    def evaluate(models, no_check=False):

        result = np.zeros(
            (len(evaluation_models), 6)
        )

        def walk(history, budget, spent):

            if budget == 0 or no_check:

                i = -1

            else:

                _, i = plan(
                    history,
                    min(HORIZON, budget),
                    models
                )

            if i != -1:

                for y in [0, 1]:

                    walk(
                        extend(history, i, y),
                        budget-1,
                        spent+costs[i]
                    )

                return

            b = assumed_joint(
                history, models
            )

            b = b/b.sum()

            action_index = int(
                np.argmin(loss @ b)
            )

            action = ACTIONS[
                action_index
            ]

            actual = np.asarray([
                joint(history, m)
                for m in evaluation_models
            ])

            masses = actual.sum(axis=1)

            invalid_mass = (
                actual @ STATES
            )

            valid_mass = (
                masses[:, None]
                -invalid_mass
            )

            predicted = b @ STATES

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
                *(1-predicted)**2
                +valid_mass
                *predicted**2,
                axis=1
            )

        walk((), BUDGET, 0.0)

        return result

    candidates = {
        "no_verification":
            evaluate(
                (estimated_model,),
                no_check=True
            ),

        "independent":
            evaluate(
                (independent_model,)
            ),

        "estimated":
            evaluate(
                (estimated_model,)
            ),

        "shrinkage":
            evaluate(
                (shrinkage_model,)
            ),

        "VAMP_BMA":
            evaluate(
                uncertainty_models
            )
    }

    # Robust selection excludes index 0,
    # which contains true held-out
    # evaluation parameters.

    baseline = (
        candidates["no_verification"][1:, 0]
        +candidates["no_verification"][1:, 1]
    )

    choice = "no_verification"
    best = float(baseline.mean())

    for name, metrics in candidates.items():

        total = (
            metrics[1:, 0]
            +metrics[1:, 1]
        )

        excess = float(
            np.max(total-baseline)
        )

        if (
            excess <= TOL
            and total.mean() < best-TOL
        ):

            choice = name
            best = float(total.mean())

    candidates["VAMP_AR"] = (
        candidates[choice]
    )

    selected = candidates[
        "VAMP_AR"
    ]

    worst_excess = float(
        np.max(
            selected[1:, 0]
            +selected[1:, 1]
            -baseline
        )
    )

    candidates["informed_reference"] = (
        evaluate((true_model,))
    )

    rows = []

    for policy in POLICIES:

        d, c, n, s, u, b = (
            candidates[policy][0]
        )

        rows.append({
            "policy": policy,
            "decision_loss": d,
            "verification_cost": c,
            "total_loss": d+c,
            "expected_checks": n,
            "expected_stale_reuse": s,
            "expected_unnecessary_repair": u,
            "brier_score": b,
            "adaptive_choice": choice,
            "adaptive_worst_excess":
                worst_excess
        })

    return rows

print("="*70)
print("VAMP V1 - E01.6 DEPENDENCY ESTIMATION")
print("="*70)

scenarios = []

for trial in range(TRIALS):

    scenarios.append({
        "p": rng.uniform(0.05, 0.45),
        "accuracy": rng.uniform(0.65, 0.95),
        "stale": rng.uniform(30, 150, N),
        "repair": rng.uniform(5, 35, N),
        "costs": rng.uniform(1, 12, N)
    })

rows = []
estimation_rows = []
start = time.perf_counter()

for rho_index, rho in enumerate(
    CORRELATIONS
):

    for trial, s in enumerate(
        scenarios
    ):

        history_rng = (
            np.random.default_rng(
                np.random.SeedSequence([
                    SEED,
                    rho_index,
                    trial,
                    100
                ])
            )
        )

        # Nested historical samples:
        # the 20-sample dataset is a subset
        # of the 100- and 500-sample datasets.

        x = sample_states(
            s["p"],
            rho,
            max(SAMPLE_SIZES),
            history_rng
        )

        errors = (
            history_rng.random(x.shape)
            >s["accuracy"]
        )

        verified = np.logical_xor(
            x, errors
        ).astype(int)

        for n in SAMPLE_SIZES:

            fit_rng = (
                np.random.default_rng(
                    np.random.SeedSequence([
                        SEED,
                        rho_index,
                        trial,
                        n
                    ])
                )
            )

            fit = fit_history(
                x[:n],
                verified[:n],
                fit_rng
            )

            estimation_rows.append({
                "trial": trial,
                "training_correlation": rho,
                "sample_size": n,
                "true_p": s["p"],
                "true_accuracy":
                    s["accuracy"],
                "estimated_p":
                    fit["p_hat"],
                "estimated_correlation":
                    fit["rho_hat"],
                "shrinkage_correlation":
                    fit["rho_shrink"],
                "estimated_accuracy":
                    fit["accuracy_hat"],
                "rho_lower":
                    fit["rho_lower"],
                "rho_upper":
                    fit["rho_upper"],
                "accuracy_lower":
                    fit["accuracy_lower"],
                "accuracy_upper":
                    fit["accuracy_upper"]
            })

            for shift in SHIFTS:

                true_rho = rho
                true_accuracy = s["accuracy"]

                if shift == "dependency_shift":

                    true_rho = 1-rho

                elif shift == "reliability_shift":

                    true_accuracy = max(
                        0.51,
                        s["accuracy"]-0.20
                    )

                results = analyse(
                    s["p"],
                    true_rho,
                    true_accuracy,
                    s["stale"],
                    s["repair"],
                    s["costs"],
                    fit
                )

                for result in results:

                    result["trial"] = trial
                    result["sample_size"] = n

                    result[
                        "training_correlation"
                    ] = rho

                    result[
                        "evaluation_correlation"
                    ] = true_rho

                    result[
                        "evaluation_accuracy"
                    ] = true_accuracy

                    result["shift"] = shift

                    rows.append(result)

        if (trial+1) % 50 == 0:

            print(
                f"rho={rho:.2f} "
                f"completed={trial+1}/{TRIALS}"
            )

df = pd.DataFrame(rows)
est = pd.DataFrame(estimation_rows)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

est.to_csv(
    OUT/"estimation_results.csv",
    index=False
)

est["rho_absolute_error"] = abs(
    est.estimated_correlation
    -est.training_correlation
)

est["shrinkage_absolute_error"] = abs(
    est.shrinkage_correlation
    -est.training_correlation
)

est["accuracy_absolute_error"] = abs(
    est.estimated_accuracy
    -est.true_accuracy
)

est["rho_covered"] = (
    (est.rho_lower
     <=est.training_correlation+TOL)
    &
    (est.rho_upper
     >=est.training_correlation-TOL)
)

est["accuracy_covered"] = (
    (est.accuracy_lower
     <=est.true_accuracy)
    &
    (est.accuracy_upper
     >=est.true_accuracy)
)

estimation_summary = est.groupby(
    "sample_size"
).agg(
    correlation_MAE=(
        "rho_absolute_error", "mean"
    ),
    shrinkage_MAE=(
        "shrinkage_absolute_error", "mean"
    ),
    accuracy_MAE=(
        "accuracy_absolute_error", "mean"
    ),
    correlation_interval_coverage=(
        "rho_covered", "mean"
    ),
    accuracy_interval_coverage=(
        "accuracy_covered", "mean"
    )
).reset_index()

estimation_summary.to_csv(
    OUT/"estimation_summary.csv",
    index=False
)

keys = [
    "shift",
    "sample_size",
    "training_correlation"
]

summary = df.groupby(
    keys+["policy"]
).agg(
    trials=("trial", "count"),
    mean_total_loss=("total_loss", "mean"),
    mean_checks=("expected_checks", "mean"),
    mean_stale_reuse=(
        "expected_stale_reuse", "mean"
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

paired["AR_vs_BMA"] = (
    paired.VAMP_BMA-paired.VAMP_AR
)

paired["AR_vs_independent"] = (
    paired.independent-paired.VAMP_AR
)

paired["shrinkage_vs_estimated"] = (
    paired.estimated-paired.shrinkage
)

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

comparison = paired.groupby(
    ["shift", "sample_size"]
)[POLICIES].mean().reset_index()

comparison.to_csv(
    OUT/"condition_comparison.csv",
    index=False
)

harmful_rows = []

for (shift, n), g in paired.groupby(
    ["shift", "sample_size"]
):

    for policy in POLICIES:

        harmful_rows.append({
            "shift": shift,
            "sample_size": n,
            "policy": policy,
            "harmful_rate":
                g[policy+"_harmful"].mean()
        })

harmful = pd.DataFrame(harmful_rows)

harmful.to_csv(
    OUT/"harmful_verification.csv",
    index=False
)

# Bootstrap unique trial identifiers.
# Retain matched correlation conditions
# within each resampled trial.

boot_rng = np.random.default_rng(SEED+1)

bootstrap = []

for (shift, n), g in paired.groupby(
    ["shift", "sample_size"]
):

    for metric in [
        "AR_vs_BMA",
        "AR_vs_independent",
        "shrinkage_vs_estimated"
    ]:

        values = g.groupby(
            "trial"
        )[metric].mean().to_numpy()

        indices = boot_rng.integers(
            0, len(values),
            size=(2000, len(values))
        )

        samples = values[indices].mean(
            axis=1
        )

        bootstrap.append({
            "shift": shift,
            "sample_size": n,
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

adaptive = df[
    df.policy == "VAMP_AR"
].copy()

selection = adaptive.groupby(
    [
        "training_correlation",
        "sample_size",
        "trial"
    ]
).agg(
    choice=("adaptive_choice", "first"),
    unique_choices=(
        "adaptive_choice", "nunique"
    ),
    worst_excess=(
        "adaptive_worst_excess", "max"
    )
).reset_index()

selection.to_csv(
    OUT/"adaptive_selection_audit.csv",
    index=False
)

fallback = selection.assign(
    fallback=(
        selection.choice
        =="no_verification"
    )
).groupby(
    "sample_size"
).fallback.mean().reset_index()

fallback.to_csv(
    OUT/"fallback_summary.csv",
    index=False
)

tests = {
    "complete_design":
        bool(len(df) == 63000),

    "complete_paired_design":
        bool(len(paired) == 9000),

    "complete_estimation_design":
        bool(len(est) == 3000),

    "complete_selection_design":
        bool(len(selection) == 3000),

    "unique_policy_records":
        bool(not df.duplicated(
            keys+["trial", "policy"]
        ).any()),

    "finite_losses":
        bool(np.isfinite(
            df.total_loss
        ).all()),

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

    "valid_dependency_estimates":
        bool(est.estimated_correlation
             .between(0, 1).all()),

    "valid_reliability_estimates":
        bool(est.estimated_accuracy
             .between(0, 1).all()),

    "valid_brier_scores":
        bool(df.brier_score
             .between(-TOL, 1+TOL).all()),

    "shrinkage_towards_independence":
        bool(np.all(
            est.shrinkage_correlation
            <=est.estimated_correlation+TOL
        )),

    "adaptive_in_set_safeguard":
        bool(
            selection.worst_excess.max()
            <=TOL
        ),

    "selection_invariant_to_heldout_shift":
        bool(
            selection.unique_choices.max()
            ==1
        ),

    "no_check_cost_zero":
        bool(np.allclose(
            df.loc[
                df.policy=="no_verification",
                "verification_cost"
            ],
            0
        ))
}

# Figure 1: Estimation accuracy.

fig, ax = plt.subplots(figsize=(8, 5))

for column, label in [
    ("correlation_MAE", "Dependency estimate"),
    ("shrinkage_MAE", "Shrinkage estimate"),
    ("accuracy_MAE", "Verifier accuracy")
]:

    ax.plot(
        estimation_summary.sample_size,
        estimation_summary[column],
        marker="o",
        label=label
    )

ax.set_xscale("log")
ax.set_xlabel("Historical snapshots")
ax.set_ylabel("Mean absolute error")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"estimation_accuracy.png",
    dpi=600
)

plt.close(fig)

# Figure 2: Stationary decision loss.

g = comparison[
    comparison.shift=="stationary"
]

fig, ax = plt.subplots(figsize=(9, 5))

for policy in POLICIES:

    ax.plot(
        g.sample_size,
        g[policy],
        marker="o",
        label=policy
    )

ax.set_xscale("log")
ax.set_xlabel("Historical snapshots")
ax.set_ylabel("Expected total loss")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"stationary_performance.png",
    dpi=600
)

plt.close(fig)

# Figure 3: Distribution-shift performance.

g = comparison[
    comparison.sample_size==500
]

ax = g.set_index(
    "shift"
)[POLICIES].plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_ylabel("Expected total loss")
ax.set_xlabel("Evaluation condition")
ax.legend(fontsize=8)
plt.xticks(rotation=15, ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"distribution_shift.png",
    dpi=600
)

plt.close()

# Figure 4: Adaptive fallback.

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    fallback.sample_size,
    100*fallback.fallback,
    marker="o"
)

ax.set_xscale("log")
ax.set_xlabel("Historical snapshots")
ax.set_ylabel("No-verification fallback (%)")
ax.set_ylim(0, 100)
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"adaptive_fallback.png",
    dpi=600
)

plt.close(fig)

report = {
    "experiment": "V-E01.6",
    "seed": SEED,
    "unique_scenarios": TRIALS,
    "historical_sample_sizes":
        SAMPLE_SIZES,
    "correlation_levels":
        CORRELATIONS,
    "distribution_conditions":
        SHIFTS,
    "scenario_condition_pairs":
        len(paired),
    "policy_evaluations":
        len(df),
    "estimation_cases":
        len(est),
    "adaptive_selection_cases":
        len(selection),
    "adaptive_fallback_cases":
        int(
            (
                selection.choice
                =="no_verification"
            ).sum()
        ),
    "adaptive_harmful_cases":
        int(paired.VAMP_AR_harmful.sum()),
    "BMA_harmful_cases":
        int(paired.VAMP_BMA_harmful.sum()),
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
print("ESTIMATION SUMMARY")

print(
    estimation_summary.round(6)
    .to_string(index=False)
)

print("-"*70)
print("CONDITION COMPARISON")

print(
    comparison.round(6)
    .to_string(index=False)
)

print("-"*70)
print("HARMFUL VERIFICATION RATES")

print(
    harmful[
        harmful.policy.isin([
            "estimated",
            "VAMP_BMA",
            "VAMP_AR"
        ])
    ].round(6).to_string(index=False)
)

print("-"*70)
print("ADAPTIVE FALLBACK")

print(
    fallback.round(6)
    .to_string(index=False)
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
    raise SystemExit("E01.6 VALIDATION FAILED")

print("E01.6: ALL VALIDATION TESTS PASSED")
