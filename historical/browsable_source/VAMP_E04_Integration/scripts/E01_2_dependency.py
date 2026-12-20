import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("V1/results/E01_2")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261212
rng = np.random.default_rng(SEED)
TOL = 1e-10

# 0 = valid, 1 = invalid
states = np.array(list(product([0, 1], repeat=3)))
actions = states.copy()

def joint_prior(p, rho):
    """
    Mixture of independent invalidation and
    a perfectly shared invalidation event.

    All three items have marginal invalidity p.
    Pairwise correlation equals rho.
    """
    independent = np.prod(
        np.where(states == 1, p, 1-p), axis=1
    )

    shared = np.zeros(len(states))
    shared[0] = 1-p
    shared[-1] = p

    return (1-rho)*independent + rho*shared

def loss_matrix(stale_losses, repair_costs):
    losses = []

    for action in actions:
        repair = action * repair_costs
        reuse = (1-action) * states * stale_losses
        losses.append(np.sum(repair + reuse, axis=1))

    return np.asarray(losses)

def observation_kernel(item, accuracy):
    invalid = states[:, item]

    positive = np.where(
        invalid == 1, accuracy, 1-accuracy
    )

    return np.vstack([1-positive, positive])

def risk(belief, loss):
    return float(np.min(loss @ belief))

def select_action(belief, loss):
    return int(np.argmin(loss @ belief))

def estimated_voi(belief, loss, kernel):
    prior_risk = risk(belief, loss)
    posterior_risk = 0.0

    for likelihood in kernel:
        joint = belief * likelihood
        posterior_risk += np.min(loss @ joint)

    return prior_risk - posterior_risk

def actual_policy_loss(
    true_belief,
    model_belief,
    loss,
    kernel,
    cost
):
    if kernel is None:
        action = select_action(model_belief, loss)
        return float(loss[action] @ true_belief)

    expected_loss = 0.0

    for likelihood in kernel:
        model_joint = model_belief * likelihood
        true_joint = true_belief * likelihood

        if model_joint.sum() > TOL:
            action = select_action(
                model_joint / model_joint.sum(), loss
            )
        else:
            action = select_action(model_belief, loss)

        expected_loss += loss[action] @ true_joint

    return float(expected_loss + cost)

def choose_verification(belief, loss, kernels, costs):
    scores = np.array([
        estimated_voi(belief, loss, k)-c
        for k, c in zip(kernels, costs)
    ])

    best = int(np.argmax(scores))

    return best if scores[best] > TOL else -1

rows = []

CORRELATIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
N_TRIALS = 1000

print("=" * 65)
print("VAMP V1 - E01.2 DEPENDENCY-AWARE VERIFICATION")
print("=" * 65)

# Use matched parameters across correlation levels.
scenarios = []

for trial in range(N_TRIALS):
    scenarios.append({
        "p": rng.uniform(0.05, 0.45),
        "stale": rng.uniform(30, 150, size=3),
        "repair": rng.uniform(5, 35, size=3),
        "accuracy": rng.uniform(0.75, 0.99, size=3),
        "costs": rng.uniform(1, 12, size=3)
    })

for rho in CORRELATIONS:
    for trial, scenario in enumerate(scenarios):
        p = scenario["p"]

        true_belief = joint_prior(p, rho)
        independent_belief = joint_prior(p, 0.0)

        # Deliberately incorrect correlation estimate.
        wrong_rho = 1.0-rho
        wrong_belief = joint_prior(p, wrong_rho)

        loss = loss_matrix(
            scenario["stale"], scenario["repair"]
        )

        costs = scenario["costs"]

        kernels = [
            observation_kernel(i, scenario["accuracy"][i])
            for i in range(3)
        ]

        independent_choice = choose_verification(
            independent_belief, loss, kernels, costs
        )

        dependency_choice = choose_verification(
            true_belief, loss, kernels, costs
        )

        wrong_choice = choose_verification(
            wrong_belief, loss, kernels, costs
        )

        def evaluate(choice, model):
            if choice == -1:
                return actual_policy_loss(
                    true_belief, model, loss, None, 0.0
                )

            return actual_policy_loss(
                true_belief,
                model,
                loss,
                kernels[choice],
                costs[choice]
            )

        independent_loss = evaluate(
            independent_choice, independent_belief
        )

        # Isolate allocation from posterior inference.
        independent_joint_loss = evaluate(
            independent_choice, true_belief
        )

        dependency_loss = evaluate(
            dependency_choice, true_belief
        )

        wrong_loss = evaluate(
            wrong_choice, wrong_belief
        )

        no_check_loss = evaluate(-1, true_belief)

        # Exact model-informed reference over all
        # single-check options, including no check.
        exact_loss = min(
            evaluate(i, true_belief)
            for i in [-1, 0, 1, 2]
        )

        rows.append({
            "trial": trial,
            "correlation": rho,
            "invalidity_probability": p,
            "independent_choice": independent_choice,
            "dependency_choice": dependency_choice,
            "misspecified_choice": wrong_choice,
            "no_check_loss": no_check_loss,
            "independent_loss": independent_loss,
            "independent_joint_loss": independent_joint_loss,
            "dependency_loss": dependency_loss,
            "misspecified_loss": wrong_loss,
            "exact_reference_loss": exact_loss,
            "allocation_gain":
                independent_joint_loss-dependency_loss,
            "inference_gain":
                independent_loss-independent_joint_loss,
            "total_gain":
                independent_loss-dependency_loss,
            "misspecification_regret":
                wrong_loss-dependency_loss,
            "optimality_gap":
                dependency_loss-exact_loss
        })

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "trial_results.csv", index=False
)

summary = df.groupby("correlation").agg(
    trials=("trial", "count"),
    no_check_loss=("no_check_loss", "mean"),
    independent_loss=("independent_loss", "mean"),
    independent_joint_loss=("independent_joint_loss", "mean"),
    dependency_loss=("dependency_loss", "mean"),
    misspecified_loss=("misspecified_loss", "mean"),
    allocation_gain=("allocation_gain", "mean"),
    inference_gain=("inference_gain", "mean"),
    total_gain=("total_gain", "mean"),
    misspecification_regret=("misspecification_regret", "mean")
).reset_index()

summary["relative_reduction_pct"] = (
    100 * summary["total_gain"]
    / summary["independent_loss"]
)

summary.to_csv(
    OUT / "correlation_summary.csv", index=False
)

# Paired bootstrap confidence intervals.
bootstrap_rows = []

for rho, group in df.groupby("correlation"):
    values = group["total_gain"].to_numpy()
    samples = rng.choice(
        values,
        size=(2000, len(values)),
        replace=True
    ).mean(axis=1)

    bootstrap_rows.append({
        "correlation": rho,
        "mean_gain": values.mean(),
        "ci_lower": np.quantile(samples, 0.025),
        "ci_upper": np.quantile(samples, 0.975),
        "win_rate": np.mean(values > TOL),
        "tie_rate": np.mean(np.abs(values) <= TOL),
        "loss_rate": np.mean(values < -TOL)
    })

pd.DataFrame(bootstrap_rows).to_csv(
    OUT / "paired_bootstrap.csv", index=False
)

# Implementation validation.
tests = {
    "independent_equivalence": bool(
        np.allclose(
            df.loc[df.correlation == 0, "total_gain"],
            0.0,
            atol=TOL
        )
    ),
    "exact_reference_agreement": bool(
        np.allclose(df.optimality_gap, 0.0, atol=TOL)
    ),
    "nonnegative_allocation_gain": bool(
        df.allocation_gain.min() >= -TOL
    ),
    "nonnegative_total_gain": bool(
        df.total_gain.min() >= -TOL
    ),
    "nonnegative_misspecification_regret": bool(
        df.misspecification_regret.min() >= -TOL
    ),
    "gain_decomposition": bool(
        np.allclose(
            df.total_gain,
            df.allocation_gain + df.inference_gain,
            atol=TOL
        )
    )
}

# Figure 1: Expected decision loss.
fig, ax = plt.subplots(figsize=(8, 5))

for col, label in [
    ("no_check_loss", "No verification"),
    ("independent_loss", "Independent"),
    ("independent_joint_loss", "Independent allocation + joint inference"),
    ("dependency_loss", "Dependency-aware"),
    ("misspecified_loss", "Misspecified dependency")
]:
    ax.plot(
        summary.correlation,
        summary[col],
        marker="o",
        label=label
    )

ax.set_xlabel("Pairwise validity correlation")
ax.set_ylabel("Mean expected decision loss")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "decision_loss.png", dpi=600)
plt.close(fig)

# Figure 2: Decomposition of expected gains.
fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    summary.correlation,
    summary.allocation_gain,
    width=0.14,
    label="Allocation gain"
)

ax.bar(
    summary.correlation,
    summary.inference_gain,
    bottom=summary.allocation_gain,
    width=0.14,
    label="Inference gain"
)

ax.set_xlabel("Pairwise validity correlation")
ax.set_ylabel("Mean expected loss reduction")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "gain_decomposition.png", dpi=600)
plt.close(fig)

report = {
    "experiment": "V-E01.2",
    "seed": SEED,
    "unique_scenarios": N_TRIALS,
    "correlation_conditions": len(CORRELATIONS),
    "scenario_condition_pairs": len(df),
    "maximum_checks_per_task": 1,
    "tests": tests,
    "passed": sum(tests.values()),
    "failed": len(tests)-sum(tests.values())
}

(OUT / "summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(summary.round(4).to_string(index=False))
print("-" * 65)

for name, passed in tests.items():
    print(f"{name:40s} {'PASS' if passed else 'FAIL'}")

print("-" * 65)
print(json.dumps(report, indent=2))
print("Outputs:", OUT.resolve())

if not all(tests.values()):
    raise SystemExit("E01.2 VALIDATION FAILED")

print("E01.2: ALL VALIDATION TESTS PASSED")
