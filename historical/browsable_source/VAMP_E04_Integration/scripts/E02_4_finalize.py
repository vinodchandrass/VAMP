import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

start_finalize = time.perf_counter()

OUT = Path("V1/results/E02_4")

# ------------------------------------------------
# Load environmental definitions into an
# isolated namespace to avoid name collisions.
# ------------------------------------------------

source = Path(
    "V1/scripts/E02_4_dynamic_dependency.py"
).read_text(encoding="utf-8-sig")

marker = "# Pre-execution checks"

assert marker in source

namespace = {
    "__name__": "E02_4_recovery"
}

exec(
    compile(
        source.split(marker,1)[0],
        "E02_4_clean_definitions",
        "exec"
    ),
    namespace
)

dynamic_scenario = namespace[
    "dynamic_scenario"
]

T = namespace["T"]

SHIFT_REPS = namespace[
    "SHIFT_REPS"
]

SHIFT_REGIMES = namespace[
    "SHIFT_REGIMES"
]

FROZEN_THRESHOLD = namespace[
    "FROZEN_THRESHOLD"
]

print("="*70)
print("VAMP V1 - E02.4 FINAL VALIDATION")
print("="*70)

# ------------------------------------------------
# Recover completed experimental results
# ------------------------------------------------

df = pd.read_csv(
    OUT/"trial_results.csv"
)

paired = pd.read_csv(
    OUT/"paired_results.csv"
)

temporal = pd.read_csv(
    OUT/"temporal_results.csv.gz"
)

boot = pd.read_csv(
    OUT/"paired_bootstrap.csv"
)

recovery = pd.read_csv(
    OUT/"recovery_results.csv"
)

environment = pd.read_csv(
    OUT/"environment_validation.csv"
)

environment_summary = pd.read_csv(
    OUT/"environment_summary.csv"
)

comparison = pd.read_csv(
    OUT/"loss_comparison.csv"
)

gate_summary = pd.read_csv(
    OUT/"gate_summary.csv"
)

recovery_summary = pd.read_csv(
    OUT/"recovery_summary.csv"
)

phase_summary = pd.read_csv(
    OUT/"phase_loss_summary.csv"
)

eg_trials = df[
    df["policy"]=="VAMP_EG"
].copy()

print("Saved experimental results loaded.")

# ------------------------------------------------
# Reconstruct environmental validation only
# ------------------------------------------------

scenario_a = dynamic_scenario(
    "D05_group_change",0
)

scenario_b = dynamic_scenario(
    "D05_group_change",0
)

matched_structure = True

max_hazard_error = 0.0

for rep in range(SHIFT_REPS):

    s1 = dynamic_scenario(
        "D05_group_change",rep
    )

    s2 = dynamic_scenario(
        "D07_corr_control",rep
    )

    matched_structure &= bool(
        np.array_equal(
            s1["drift_events"][:100],
            s2["drift_events"][:100]
        )
    )

for regime in SHIFT_REGIMES:

    s = dynamic_scenario(
        regime,0
    )

    effective = (
        1-np.prod(
            1-s["hazards"],
            axis=1
        )
    )

    max_hazard_error = max(
        max_hazard_error,
        float(np.max(
            np.abs(effective-0.025)
        ))
    )

no_check = paired.pivot(
    index=["regime","replication"],
    columns="budget",
    values="no_verification"
)

def all_true(series):

    return bool(
        series.astype(str)
        .str.lower()
        .eq("true")
        .all()
    )

# ------------------------------------------------
# Original 23 validation tests
# ------------------------------------------------

tests = {

    "complete_policy_design":
        bool(len(df)==5600),

    "complete_paired_design":
        bool(len(paired)==700),

    "complete_temporal_design":
        bool(len(temporal)==700000),

    "complete_bootstrap_design":
        bool(len(boot)==98),

    "complete_recovery_design":
        bool(len(recovery)==500),

    "complete_environment_design":
        bool(len(environment)==3500),

    "unique_policy_records":
        bool(not df.duplicated([
            "regime",
            "replication",
            "budget",
            "policy"
        ]).any()),

    "unique_temporal_records":
        bool(not temporal.duplicated([
            "regime",
            "replication",
            "budget",
            "policy",
            "time"
        ]).any()),

    "finite_primary_metrics":
        bool(np.isfinite(
            df[[
                "total_loss",
                "loss_per_step",
                "stale_loss",
                "verification_cost",
                "repair_cost"
            ]].to_numpy()
        ).all()),

    "loss_decomposition":
        bool(np.allclose(
            df["total_loss"],
            df["stale_loss"]
            +df["verification_cost"]
            +df["repair_cost"]
        )),

    "valid_verification_budgets":
        bool((
            df["checks"]
            <=df["budget"]*T
        ).all()),

    "valid_gate_conditions":
        all_true(
            eg_trials["valid_gate"]
        ),

    "valid_gate_repairs":
        all_true(
            eg_trials["valid_repairs"]
        ),

    "valid_predictive_evidence":
        all_true(
            eg_trials["valid_evidence"]
        ),

    "normalised_gate_beliefs":
        bool(
            eg_trials[
                "max_mass_error"
            ].max()<1e-9
        ),

    "valid_gate_activation":
        bool(
            eg_trials[
                "gate_activation_rate"
            ].between(0,1).all()
        ),

    "valid_brier_scores":
        bool(
            df["mean_brier"]
            .between(0,1).all()
        ),

    "valid_recovery_delays":
        bool(
            (recovery["delay"]>=0).all()
            and (
                recovery["delay"]
                <=recovery["phase_end"]
                -recovery["shift_time"]
            ).all()
        ),

    "frozen_threshold_unchanged":
        bool(FROZEN_THRESHOLD==2.0),

    "matched_pre_shift_structure":
        bool(matched_structure),

    "marginal_hazard_calibration":
        bool(
            environment_summary[
                "absolute_error"
            ].max()<0.005
        ),

    "no_verification_budget_invariance":
        bool(np.allclose(
            no_check[1],
            no_check[2]
        )),

    "deterministic_environment":
        bool(np.array_equal(
            scenario_a["drift_events"],
            scenario_b["drift_events"]
        ))
}

# ------------------------------------------------
# Additional recovery-integrity checks
# ------------------------------------------------

reconstructed_loss = temporal.groupby(
    [
        "regime",
        "replication",
        "budget",
        "policy"
    ]
)["total_loss"].sum().reset_index()

merged = reconstructed_loss.merge(
    df[[
        "regime",
        "replication",
        "budget",
        "policy",
        "total_loss"
    ]],
    on=[
        "regime",
        "replication",
        "budget",
        "policy"
    ],
    suffixes=("_temporal","_trial"),
    validate="one_to_one"
)

max_temporal_loss_error = float(
    np.max(np.abs(
        merged["total_loss_temporal"]
        -merged["total_loss_trial"]
    ))
)

additional_tests = {

    "exact_marginal_hazard":
        bool(max_hazard_error<1e-12),

    "complete_temporal_trial_matching":
        bool(len(merged)==3500),

    "temporal_trial_loss_equivalence":
        bool(max_temporal_loss_error<1e-7),

    "complete_gate_trials":
        bool(len(eg_trials)==700),

    "finite_gate_evidence":
        bool(np.isfinite(
            eg_trials[
                "final_evidence_score"
            ].to_numpy()
        ).all())
}

# ------------------------------------------------
# Preserve final validation report
# ------------------------------------------------

report = {
    "experiment":"V-E02.4",
    "seed":20261218,
    "recovered_from_saved_results":True,
    "policy_simulations_repeated":False,
    "frozen_gate_threshold":
        FROZEN_THRESHOLD,
    "policy_evaluations":len(df),
    "policy_time_steps":len(df)*T,
    "paired_conditions":len(paired),
    "temporal_records":len(temporal),
    "recovery_records":len(recovery),
    "reported_main_computation_seconds":
        774.1,
    "original_total_elapsed_seconds":
        None,
    "max_marginal_hazard_error":
        float(
            environment_summary[
                "absolute_error"
            ].max()
        ),
    "max_theoretical_hazard_error":
        max_hazard_error,
    "max_temporal_loss_error":
        max_temporal_loss_error,
    "max_gate_probability_mass_error":
        float(
            eg_trials[
                "max_mass_error"
            ].max()
        ),
    "tests":tests,
    "passed":sum(tests.values()),
    "failed":
        len(tests)-sum(tests.values()),
    "additional_tests":
        additional_tests,
    "additional_passed":
        sum(additional_tests.values()),
    "additional_failed":
        len(additional_tests)
        -sum(additional_tests.values()),
    "finalization_seconds":
        time.perf_counter()-start_finalize
}

(OUT/"summary.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

# ------------------------------------------------
# Print scientific results
# ------------------------------------------------

sections = [
    (
        "DYNAMIC LOSS COMPARISON",
        comparison
    ),
    (
        "GATE ACTIVATION",
        gate_summary
    ),
    (
        "RECOVERY ANALYSIS",
        recovery_summary
    ),
    (
        "PHASE-SPECIFIC DECISION LOSS",
        phase_summary
    ),
    (
        "PRIMARY PAIRED CONTRASTS",
        boot[
            boot["contrast"].isin([
                "EG_vs_independent",
                "AD_vs_independent",
                "EG_vs_AD"
            ])
        ]
    ),
    (
        "ENVIRONMENT VALIDATION",
        environment_summary
    )
]

for title,table in sections:

    print("-"*70)
    print(title)

    print(
        table.round(6)
        .to_string(index=False)
    )

print("-"*70)
print("ORIGINAL VALIDATION")

for name,passed in tests.items():

    print(
        f"{name:48s} "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("-"*70)
print("ADDITIONAL RECOVERY VALIDATION")

for name,passed in additional_tests.items():

    print(
        f"{name:48s} "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("-"*70)
print(json.dumps(report,indent=2))

print("Outputs:",OUT.resolve())

if not (
    all(tests.values())
    and all(additional_tests.values())
):

    raise SystemExit(
        "E02.4 FINAL VALIDATION FAILED"
    )

print(
    "E02.4: ALL VALIDATION TESTS PASSED"
)
