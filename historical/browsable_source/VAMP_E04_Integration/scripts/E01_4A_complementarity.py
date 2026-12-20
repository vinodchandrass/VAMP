import json
import numpy as np
from pathlib import Path
from itertools import product

OUT = Path("V1/results/E01_4A")
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("VAMP V1 - E01.4A COMPLEMENTARITY VALIDATION")
print("=" * 65)

prior = np.array([0.9, 0.1])

loss = np.array([
    [0.0, 100.0],
    [30.0, 30.0]
])

kernel = np.array([
    [0.8, 0.2],
    [0.2, 0.8]
])

cost = 1.0

def risk(b):
    return float(np.min(loss @ b))

def expected_risk(n):
    result = 0.0

    for outcomes in product([0, 1], repeat=n):
        joint = prior.copy()

        for outcome in outcomes:
            joint *= kernel[outcome]

        result += risk(joint)

    return result

r0 = expected_risk(0)
r1 = expected_risk(1)
r2 = expected_risk(2)

voi1 = r0 - r1
voi2 = r0 - r2

posterior = prior * kernel[1]
posterior /= posterior.sum()

conditional_voi = risk(posterior) - sum(
    risk(posterior * row) for row in kernel
)

tests = {
    "analytical_single_check_value": bool(abs(voi1 - 0.2) < 1e-9),
    "positive_joint_value": bool(voi2 > 0),
    "ordinary_submodularity_violation": bool(
        voi2 - voi1 > voi1 + 1e-9
    ),
    "adaptive_submodularity_violation": bool(
        conditional_voi > voi1 + 1e-9
    ),
    "single_check_unprofitable": bool(
        voi1 - cost < 0
    ),
    "joint_checks_profitable": bool(
        voi2 - 2 * cost > 0
    )
}

report = {
    "experiment": "V-E01.4A",
    "prior_risk": r0,
    "one_check_risk": r1,
    "two_check_risk": r2,
    "single_check_gross_voi": voi1,
    "joint_gross_voi": voi2,
    "single_check_net_voi": voi1 - cost,
    "joint_net_voi": voi2 - 2 * cost,
    "conditional_voi": conditional_voi,
    "tests": tests,
    "passed": sum(tests.values()),
    "failed": len(tests) - sum(tests.values())
}

(OUT / "summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(json.dumps(report, indent=2))
print("-" * 65)

for name, passed in tests.items():
    print(f"{name:42s} {'PASS' if passed else 'FAIL'}")

print("Outputs:", OUT.resolve())

if not all(tests.values()):
    raise SystemExit("E01.4A VALIDATION FAILED")

print("E01.4A: ALL VALIDATION TESTS PASSED")

