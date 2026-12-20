import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("V1/results/E01_6")
TOL = 1e-8

df = pd.read_csv(OUT/"trial_results.csv")
est = pd.read_csv(OUT/"estimation_results.csv")
paired = pd.read_csv(OUT/"paired_results.csv")

selection = pd.read_csv(
    OUT/"adaptive_selection_audit.csv"
)

comparison = pd.read_csv(
    OUT/"condition_comparison.csv"
)

fallback = pd.read_csv(
    OUT/"fallback_summary.csv"
)

harmful = pd.read_csv(
    OUT/"harmful_verification.csv"
)

POLICIES = [
    "no_verification",
    "independent",
    "estimated",
    "shrinkage",
    "VAMP_BMA",
    "VAMP_AR",
    "informed_reference"
]

keys = [
    "shift",
    "sample_size",
    "training_correlation"
]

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
            df.expected_checks.max() <= 3+TOL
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

# Figure 2: Stationary performance.

g = comparison[
    comparison["shift"] == "stationary"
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

# Figure 3: Distribution shift.

g = comparison[
    comparison.sample_size == 500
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

# Additional figure: harmful verification
# under distribution shift.

g = harmful[
    harmful.policy == "VAMP_AR"
]

fig, ax = plt.subplots(figsize=(8, 5))

for condition, group in g.groupby("shift"):

    group = group.sort_values("sample_size")

    ax.plot(
        group.sample_size,
        100*group.harmful_rate,
        marker="o",
        label=condition
    )

ax.set_xscale("log")
ax.set_xlabel("Historical snapshots")
ax.set_ylabel("Harmful verification (%)")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"adaptive_shift_vulnerability.png",
    dpi=600
)

plt.close(fig)

report = {
    "experiment": "V-E01.6",
    "seed": 20261212,
    "unique_scenarios": int(
        df.trial.nunique()
    ),
    "scenario_condition_pairs": len(paired),
    "policy_evaluations": len(df),
    "estimation_cases": len(est),
    "adaptive_selection_cases": len(selection),
    "adaptive_fallback_cases": int(
        (
            selection.choice
            =="no_verification"
        ).sum()
    ),
    "adaptive_harmful_cases": int(
        paired.VAMP_AR_harmful.sum()
    ),
    "BMA_harmful_cases": int(
        paired.VAMP_BMA_harmful.sum()
    ),
    "recovered_from_saved_results": True,
    "computational_elapsed_seconds": None,
    "tests": tests,
    "passed": sum(tests.values()),
    "failed": len(tests)-sum(tests.values())
}

(OUT/"summary.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("="*70)
print("VAMP V1 - E01.6 RECOVERY VALIDATION")
print("="*70)

for name, passed in tests.items():

    print(
        f"{name:45s} "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("-"*70)
print(json.dumps(report, indent=2))

print("\nGENERATED OUTPUTS")

for path in sorted(OUT.iterdir()):

    print(
        f"{path.name:45s} "
        f"{path.stat().st_size:12d} bytes"
    )

if not all(tests.values()):
    raise SystemExit(
        "E01.6 RECOVERY VALIDATION FAILED"
    )

print("\nE01.6: ALL VALIDATION TESTS PASSED")
