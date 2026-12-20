import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("V1/results/E01_1")
OUT.mkdir(parents=True, exist_ok=True)

TOL = 1e-10
results = []

def bayes_risk(belief, loss):
    return float(np.min(loss @ belief))

def evaluate_voi(belief, loss, likelihood):
    belief = np.asarray(belief, dtype=float)
    loss = np.asarray(loss, dtype=float)
    likelihood = np.asarray(likelihood, dtype=float)

    assert np.isclose(belief.sum(), 1)
    assert np.all(belief >= 0)
    assert np.all(likelihood >= 0)
    assert np.allclose(likelihood.sum(axis=0), 1)

    prior_risk = bayes_risk(belief, loss)
    posterior_risk = 0.0

    for row in likelihood:
        joint = row * belief
        probability = joint.sum()

        if probability > TOL:
            posterior = joint / probability
            posterior_risk += (
                probability * bayes_risk(posterior, loss)
            )

    return prior_risk - posterior_risk

def record(test, passed, observed, expected):
    results.append({
        "test": test,
        "status": "PASS" if passed else "FAIL",
        "observed": float(observed),
        "expected": float(expected)
    })
    print(
        f"{test:45s} "
        f"{'PASS' if passed else 'FAIL'} "
        f"observed={observed:.6f}"
    )

# States: valid, invalid
belief = np.array([0.8, 0.2])

# Decisions: reuse, rederive
# Reuse costs 100 if invalid.
# Rederivation costs 15 in either state.
loss = np.array([
    [0.0, 100.0],
    [15.0, 15.0]
])

perfect = np.eye(2)

uninformative = np.array([
    [0.5, 0.5],
    [0.5, 0.5]
])

imperfect = np.array([
    [0.9, 0.1],
    [0.1, 0.9]
])

print("=" * 65)
print("VAMP V1 - E01.1 BAYESIAN INFORMATION VALUE")
print("=" * 65)

# T01: Fixed-loss expectation invariance
fixed_loss = np.array([0.0, 100.0])
prior = float(fixed_loss @ belief)

posterior_expected = 0.0

for row in imperfect:
    joint = row * belief
    probability = joint.sum()
    if probability > TOL:
        posterior_expected += probability * (
            fixed_loss @ (joint / probability)
        )

difference = prior - posterior_expected

record(
    "T01 Fixed-loss expectation invariance",
    abs(difference) < TOL,
    difference, 0.0
)

# T02: Non-negative information value
rng = np.random.default_rng(20261212)
minimum_voi = float("inf")

for _ in range(10000):
    b = rng.dirichlet(np.ones(4))
    L = rng.uniform(0, 100, size=(3, 4))
    K = rng.dirichlet(np.ones(3), size=4).T

    value = evaluate_voi(b, L, K)
    minimum_voi = min(minimum_voi, value)

record(
    "T02 Non-negative VOI: 10000 trials",
    minimum_voi >= -TOL,
    minimum_voi, 0.0
)

# T03: Uninformative verification
zero_voi = evaluate_voi(
    belief, loss, uninformative
)

record(
    "T03 Uninformative verification",
    abs(zero_voi) < TOL,
    zero_voi, 0.0
)

# T04: Perfect versus imperfect verification
perfect_voi = evaluate_voi(
    belief, loss, perfect
)

imperfect_voi = evaluate_voi(
    belief, loss, imperfect
)

record(
    "T04 Perfect dominates imperfect",
    perfect_voi >= imperfect_voi - TOL,
    perfect_voi - imperfect_voi, 0.0
)

# T05: Verification cost
verification_cost = 5.0
net_voi = perfect_voi - verification_cost

record(
    "T05 Net verification value",
    np.isclose(net_voi, 7.0),
    net_voi, 7.0
)

# T06: Dependency-aware verification
# Joint states: (B,C) valid/invalid
# B and C share a perfectly correlated parent.
joint_belief = np.array([0.8, 0.0, 0.0, 0.2])

# Decisions: independently reuse or repair B and C
joint_loss = np.array([
    [0, 80, 50, 130],
    [12, 12, 62, 62],
    [10, 90, 10, 90],
    [22, 22, 22, 22]
], dtype=float)

# Verify shared parent, revealing joint validity
parent_check = np.array([
    [1, 0, 0, 0],
    [0, 1, 1, 1]
], dtype=float)

# Independent local decision models
loss_B = np.array([
    [0, 50],
    [10, 10]
], dtype=float)

loss_C = np.array([
    [0, 80],
    [12, 12]
], dtype=float)

voi_parent = evaluate_voi(
    joint_belief, joint_loss, parent_check
)

voi_B = evaluate_voi(
    belief, loss_B, perfect
)

voi_C = evaluate_voi(
    belief, loss_C, perfect
)

record(
    "T06 Joint versus isolated decision value",
    voi_parent > max(voi_B, voi_C),
    voi_parent - max(voi_B, voi_C),
    8.0
)

# Verification reliability sensitivity
sensitivity = []

for accuracy in np.linspace(0.5, 1.0, 101):
    K = np.array([
        [accuracy, 1 - accuracy],
        [1 - accuracy, accuracy]
    ])

    value = evaluate_voi(belief, loss, K)

    sensitivity.append({
        "verifier_accuracy": accuracy,
        "gross_voi": value,
        "net_voi": value - verification_cost
    })

pd.DataFrame(sensitivity).to_csv(
    OUT / "verifier_sensitivity.csv", index=False
)

df = pd.DataFrame(results)
df.to_csv(OUT / "validation_tests.csv", index=False)

summary = {
    "experiment": "V-E01.1",
    "seed": 20261212,
    "random_trials": 10000,
    "tests": len(results),
    "passed": int((df.status == "PASS").sum()),
    "failed": int((df.status == "FAIL").sum()),
    "prior_bayes_risk": bayes_risk(belief, loss),
    "perfect_voi": perfect_voi,
    "imperfect_voi": imperfect_voi,
    "net_voi": net_voi,
    "joint_parent_voi": voi_parent,
    "isolated_B_voi": voi_B,
    "isolated_C_voi": voi_C
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("-" * 65)
print(json.dumps(summary, indent=2))
print("Outputs:", OUT.resolve())

if summary["failed"]:
    raise SystemExit("VALIDATION FAILED")

print("E01.1: ALL TESTS PASSED")
