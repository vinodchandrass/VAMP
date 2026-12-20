import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load previous validated definitions.

source_path = Path(
    "V1/scripts/E02_3C_evidence_gate.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = 'print("="*70)'

assert marker in source

exec(
    compile(
        source.split(marker,1)[0],
        "E02_3C_definitions",
        "exec"
    ),
    globals()
)

OUT = Path("V1/results/E02_4")
OUT.mkdir(parents=True,exist_ok=True)

SHIFT_SEED = 20261218
SHIFT_REPS = 50

MARGINAL_HAZARD = 0.025
HIGH_ALPHA = 0.85

SHIFT_REGIMES = [
    "D01_ind_to_corr",
    "D02_corr_to_ind",
    "D03_gradual",
    "D04_recurring",
    "D05_group_change",
    "D06_ind_control",
    "D07_corr_control"
]

SHIFT_POLICIES = [
    "Independent_G",
    "VAMP_D_greedy",
    "VAMP_BMA_G",
    "VAMP_AD_G",
    "VAMP_EG",
    "expected_loss",
    "no_verification",
    "Informed_G"
]

protocol_path = Path(
    "V1/results/E02_3C/frozen_protocol.json"
)

protocol = json.loads(
    protocol_path.read_text(
        encoding="utf-8"
    )
)

FROZEN_THRESHOLD = float(
    protocol["frozen_threshold"]
)

assert FROZEN_THRESHOLD == 2.0
assert N == 10
assert G == 2
assert K == 5
assert T == 200

# ------------------------------------------------
# Dynamic dependency environment
# ------------------------------------------------

def dependency_profile(regime):

    alpha = np.zeros(T)

    if regime=="D01_ind_to_corr":

        alpha[T//2:] = HIGH_ALPHA

    elif regime=="D02_corr_to_ind":

        alpha[:T//2] = HIGH_ALPHA

    elif regime=="D03_gradual":

        alpha = np.linspace(
            0,HIGH_ALPHA,T
        )

    elif regime=="D04_recurring":

        alpha = np.where(
            (np.arange(T)//50)%2==1,
            HIGH_ALPHA,0.0
        )

    elif regime in [
        "D05_group_change",
        "D07_corr_control"
    ]:

        alpha[:] = HIGH_ALPHA

    elif regime=="D06_ind_control":

        alpha[:] = 0.0

    else:

        raise ValueError(regime)

    return alpha

def dynamic_scenario(regime,rep):

    rid = SHIFT_REGIMES.index(
        regime
    )

    # Common task and cost schedules
    # across regimes for each replication.

    base = scenario_for(
        SHIFT_SEED,
        "stationary_low",
        rep
    )

    scenario = dict(base)

    rng = np.random.default_rng(
        np.random.SeedSequence([
            SHIFT_SEED,
            rep,
            991
        ])
    )

    local_uniform = rng.random(
        (T,N)
    )

    shared_uniform = rng.random(
        (T,G)
    )

    alpha = dependency_profile(
        regime
    )

    shared_hazard = (
        alpha*MARGINAL_HAZARD
    )

    local_hazard = (
        (
            MARGINAL_HAZARD
            -shared_hazard
        )
        /(1-shared_hazard)
    )

    membership = np.tile(
        np.arange(N)//K,
        (T,1)
    )

    if regime=="D05_group_change":

        # Original groups:
        # 0,1,2,3,4 | 5,6,7,8,9
        #
        # New groups:
        # 0,2,4,6,8 | 1,3,5,7,9

        membership[T//2:] = (
            np.arange(N)%G
        )

    local_events = (
        local_uniform
        <local_hazard[:,None]
    )

    shared_events = (
        shared_uniform
        <shared_hazard[:,None]
    )

    expanded_shared = (
        np.take_along_axis(
            shared_events,
            membership,
            axis=1
        )
    )

    drift_events = (
        local_events
        |expanded_shared
    )

    scenario["drift_events"] = (
        drift_events
    )

    scenario["hazards"] = (
        np.column_stack([
            local_hazard,
            shared_hazard
        ])
    )

    scenario["true_alpha"] = alpha

    scenario["true_membership"] = (
        membership
    )

    effective = (
        1-(1-local_hazard)
        *(1-shared_hazard)
    )

    assert np.allclose(
        effective,
        MARGINAL_HAZARD
    )

    return scenario

# ------------------------------------------------
# Pre-execution checks
# ------------------------------------------------

print("="*70)
print("VAMP V1 - E02.4 DYNAMIC DEPENDENCY SHIFTS")
print("="*70)

scenario_a = dynamic_scenario(
    "D05_group_change",0
)

scenario_b = dynamic_scenario(
    "D05_group_change",0
)

assert np.array_equal(
    scenario_a["drift_events"],
    scenario_b["drift_events"]
)

assert np.any(
    scenario_a["true_membership"][0]
    !=scenario_a["true_membership"][-1]
)

for regime in SHIFT_REGIMES:

    s = dynamic_scenario(
        regime,0
    )

    assert s["drift_events"].shape == (
        T,N
    )

    assert np.allclose(
        1-np.prod(
            1-s["hazards"],
            axis=1
        ),
        MARGINAL_HAZARD
    )

print("Environmental prechecks: PASS")

# Preserve protocol before evaluation.

frozen = {
    "experiment":"V-E02.4",
    "seed":SHIFT_SEED,
    "replications":SHIFT_REPS,
    "time_steps":T,
    "memory_items":N,
    "dependency_groups":G,
    "regimes":SHIFT_REGIMES,
    "policies":SHIFT_POLICIES,
    "budgets":BUDGETS,
    "marginal_hazard":
        MARGINAL_HAZARD,
    "high_alpha":HIGH_ALPHA,
    "frozen_gate_threshold":
        FROZEN_THRESHOLD,
    "minimum_alpha":MIN_ALPHA,
    "minimum_observations":
        MIN_OBSERVATIONS,
    "discount":DISCOUNT,
    "forgetting":FORGETTING,
    "hazard_ewma_rate":EWMA_RATE,
    "source_sha256":
        hashlib.sha256(
            source_path.read_bytes()
        ).hexdigest(),
    "informed_reference_limitation":
        "Known hazards; fixed original grouping"
}

(OUT/"frozen_protocol.json").write_text(
    json.dumps(frozen,indent=2),
    encoding="utf-8"
)

# ------------------------------------------------
# Main evaluation
# ------------------------------------------------

start = time.perf_counter()

rows = []
temporal_rows = []
environment_rows = []

for regime in SHIFT_REGIMES:

    for rep in range(SHIFT_REPS):

        scenario = dynamic_scenario(
            regime,rep
        )

        events = scenario[
            "drift_events"
        ]

        alpha = scenario[
            "true_alpha"
        ]

        for block in range(T//20):

            sl = slice(
                block*20,
                (block+1)*20
            )

            environment_rows.append({
                "regime":regime,
                "replication":rep,
                "block":block,
                "true_alpha":
                    float(alpha[sl].mean()),
                "observed_event_rate":
                    float(events[sl].mean()),
                "expected_event_rate":
                    MARGINAL_HAZARD
            })

        for budget in BUDGETS:

            for policy in SHIFT_POLICIES:

                result,trace = (
                    evaluate_policy(
                        policy,
                        budget,
                        scenario,
                        FROZEN_THRESHOLD
                    )
                )

                rows.append({
                    "regime":regime,
                    "replication":rep,
                    "budget":budget,
                    "policy":policy,
                    **result
                })

                # These policies expose
                # the required temporal fields.

                if policy not in [
                    "Independent_G",
                    "VAMP_BMA_G",
                    "VAMP_AD_G",
                    "VAMP_EG",
                    "Informed_G"
                ]:

                    continue

                tr = pd.DataFrame(trace)

                assert len(tr)==T

                assert np.array_equal(
                    tr["time"].to_numpy(),
                    np.arange(T)
                )

                tr["true_alpha"] = alpha

                tr["block"] = (
                    tr["time"]//20
                )

                # Use complete time-step
                # records for recovery analysis.

                for record in tr.to_dict(
                    orient="records"
                ):

                    temporal_rows.append({
                        "regime":regime,
                        "replication":rep,
                        "budget":budget,
                        "policy":policy,
                        **record
                    })

        if (rep+1)%10==0:

            print(
                f"{regime:24s} "
                f"{rep+1}/{SHIFT_REPS} "
                f"elapsed="
                f"{time.perf_counter()-start:.1f}s",
                flush=True
            )

    pd.DataFrame(rows).to_csv(
        OUT/"checkpoint_trials.csv",
        index=False
    )

    pd.DataFrame(
        temporal_rows
    ).to_csv(
        OUT/"checkpoint_temporal.csv.gz",
        index=False,
        compression="gzip"
    )

df = pd.DataFrame(rows)

temporal = pd.DataFrame(
    temporal_rows
)

environment = pd.DataFrame(
    environment_rows
)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

temporal.to_csv(
    OUT/"temporal_results.csv.gz",
    index=False,
    compression="gzip"
)

environment.to_csv(
    OUT/"environment_validation.csv",
    index=False
)

# ------------------------------------------------
# Policy comparisons
# ------------------------------------------------

summary = df.groupby(
    ["regime","budget","policy"]
)[
    [
        "total_loss",
        "loss_per_step",
        "stale_loss",
        "verification_cost",
        "repair_cost",
        "checks",
        "repairs",
        "stale_reuses",
        "off_task_checks",
        "mean_brier"
    ]
].mean().reset_index()

summary.to_csv(
    OUT/"policy_summary.csv",
    index=False
)

comparison = summary.pivot(
    index=["regime","budget"],
    columns="policy",
    values="loss_per_step"
).reset_index()

comparison.to_csv(
    OUT/"loss_comparison.csv",
    index=False
)

paired = df.pivot(
    index=[
        "regime",
        "replication",
        "budget"
    ],
    columns="policy",
    values="loss_per_step"
).reset_index()

CONTRASTS = {
    "EG_vs_independent":
        ("Independent_G","VAMP_EG"),

    "AD_vs_independent":
        ("Independent_G","VAMP_AD_G"),

    "BMA_vs_independent":
        ("Independent_G","VAMP_BMA_G"),

    "EG_vs_AD":
        ("VAMP_AD_G","VAMP_EG"),

    "EG_vs_expected_loss":
        ("expected_loss","VAMP_EG"),

    "AD_vs_expected_loss":
        ("expected_loss","VAMP_AD_G"),

    "EG_vs_fixed":
        ("VAMP_D_greedy","VAMP_EG")
}

for name,(baseline,method) in (
    CONTRASTS.items()
):

    paired[name] = (
        paired[baseline]
        -paired[method]
    )

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

rng = np.random.default_rng(
    SHIFT_SEED+1
)

bootstrap = []

for (regime,budget),group in (
    paired.groupby(
        ["regime","budget"]
    )
):

    for name in CONTRASTS:

        x = group[name].to_numpy()

        idx = rng.integers(
            0,len(x),
            size=(2000,len(x))
        )

        means = x[idx].mean(axis=1)

        bootstrap.append({
            "regime":regime,
            "budget":budget,
            "contrast":name,
            "mean_gain":x.mean(),
            "ci_lower":
                np.quantile(means,0.025),
            "ci_upper":
                np.quantile(means,0.975),
            "win_rate":
                np.mean(x>1e-9),
            "tie_rate":
                np.mean(abs(x)<=1e-9),
            "loss_rate":
                np.mean(x< -1e-9)
        })

boot = pd.DataFrame(bootstrap)

boot.to_csv(
    OUT/"paired_bootstrap.csv",
    index=False
)

# ------------------------------------------------
# Adaptation and recovery
# ------------------------------------------------

eg = temporal[
    temporal["policy"]=="VAMP_EG"
].copy()

def sustained_delay(
    values,target,start,end,
    window=10
):

    # Return the delay to the first
    # sustained target state.
    # Unrecovered observations are censored.

    for t in range(
        start,end-window+1
    ):

        if np.all(
            values[t:t+window]==target
        ):

            return (
                t-start,
                False
            )

    return (
        end-start,
        True
    )

SHIFT_EVENTS = {
    "D01_ind_to_corr":[
        (100,200,1)
    ],
    "D02_corr_to_ind":[
        (100,200,0)
    ],
    "D04_recurring":[
        (50,100,1),
        (100,150,0),
        (150,200,1)
    ]
}

recovery = []

for keys,group in eg.groupby(
    [
        "regime",
        "replication",
        "budget"
    ]
):

    regime,rep,budget = keys

    if regime not in SHIFT_EVENTS:
        continue

    group = group.sort_values(
        "time"
    )

    gate = group[
        "gate_active"
    ].to_numpy(dtype=int)

    for onset,end,target in (
        SHIFT_EVENTS[regime]
    ):

        delay,censored = (
            sustained_delay(
                gate,target,
                onset,end
            )
        )

        recovery.append({
            "regime":regime,
            "replication":rep,
            "budget":budget,
            "shift_time":onset,
            "phase_end":end,
            "target_gate_state":target,
            "gate_state_before_shift":
                int(gate[onset-1]),
            "already_in_target_state":
                bool(gate[onset-1]==target),
            "delay":delay,
            "censored":censored,
            "phase_activation_rate":
                float(gate[onset:end].mean())
        })

recovery = pd.DataFrame(recovery)

recovery.to_csv(
    OUT/"recovery_results.csv",
    index=False
)

recovery["observed_delay"] = (
    recovery["delay"].where(
        ~recovery["censored"]
    )
)

recovery_summary = recovery.groupby(
    [
        "regime",
        "budget",
        "shift_time",
        "target_gate_state"
    ]
).agg(
    observations=(
        "delay","size"
    ),
    censoring_rate=(
        "censored","mean"
    ),
    restricted_mean_delay=(
        "delay","mean"
    ),
    median_observed_delay=(
        "observed_delay","median"
    ),
    already_target_rate=(
        "already_in_target_state","mean"
    ),
    activation_rate=(
        "phase_activation_rate","mean"
    )
).reset_index()

recovery_summary.to_csv(
    OUT/"recovery_summary.csv",
    index=False
)

# Phase-specific decision loss.
# Includes costs of verification and repair.

temporal["phase"] = np.where(
    temporal["time"]<T//2,
    "first_half",
    "second_half"
)

phase = temporal.groupby(
    [
        "regime",
        "replication",
        "budget",
        "policy",
        "phase"
    ]
)["total_loss"].sum().reset_index()

phase_paired = phase.pivot(
    index=[
        "regime",
        "replication",
        "budget",
        "phase"
    ],
    columns="policy",
    values="total_loss"
).reset_index()

phase_paired["EG_gain_vs_independent"] = (
    phase_paired["Independent_G"]
    -phase_paired["VAMP_EG"]
)

phase_paired["AD_gain_vs_independent"] = (
    phase_paired["Independent_G"]
    -phase_paired["VAMP_AD_G"]
)

phase_paired["EG_excess_vs_informed"] = (
    phase_paired["VAMP_EG"]
    -phase_paired["Informed_G"]
)

phase_paired.to_csv(
    OUT/"phase_paired_results.csv",
    index=False
)

phase_summary = phase_paired.groupby(
    ["regime","budget","phase"]
)[
    [
        "EG_gain_vs_independent",
        "AD_gain_vs_independent",
        "EG_excess_vs_informed"
    ]
].mean().reset_index()

phase_summary.to_csv(
    OUT/"phase_loss_summary.csv",
    index=False
)

# ------------------------------------------------
# Gate and dependency diagnostics
# ------------------------------------------------

gate_summary = eg.groupby(
    ["regime","budget"]
).agg(
    activation_rate=(
        "gate_active","mean"
    ),
    mean_alpha=(
        "estimated_alpha","mean"
    ),
    mean_evidence=(
        "evidence_score","mean"
    ),
    mean_true_alpha=(
        "true_alpha","mean"
    )
).reset_index()

gate_summary.to_csv(
    OUT/"gate_summary.csv",
    index=False
)

block_summary = temporal.groupby(
    [
        "regime",
        "budget",
        "policy",
        "block"
    ]
).mean(
    numeric_only=True
).reset_index()

block_summary.to_csv(
    OUT/"temporal_summary.csv",
    index=False
)

environment_summary = environment.groupby(
    "regime"
)[
    [
        "observed_event_rate",
        "expected_event_rate"
    ]
].mean().reset_index()

environment_summary["absolute_error"] = (
    environment_summary[
        "observed_event_rate"
    ]
    -environment_summary[
        "expected_event_rate"
    ]
).abs()

environment_summary.to_csv(
    OUT/"environment_summary.csv",
    index=False
)

# ------------------------------------------------
# Figures - 600 dpi
# ------------------------------------------------

plot_methods = [
    "Independent_G",
    "VAMP_D_greedy",
    "VAMP_BMA_G",
    "VAMP_AD_G",
    "VAMP_EG",
    "expected_loss",
    "Informed_G"
]

g = comparison[
    comparison["budget"]==2
]

ax = g.set_index(
    "regime"
)[plot_methods].plot(
    kind="bar",
    figsize=(15,7)
)

ax.set_ylabel(
    "Mean decision loss per step"
)

ax.set_xlabel("Environment")
ax.legend(fontsize=8)

plt.xticks(rotation=20,ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"dynamic_policy_comparison.png",
    dpi=600
)

plt.close()

# Dependency estimation and gate
# activation during temporal shifts.

for regime in SHIFT_REGIMES:

    g = block_summary[
        (block_summary["regime"]==regime)
        &
        (block_summary["budget"]==2)
    ]

    fig,ax = plt.subplots(
        figsize=(10,6)
    )

    for policy in [
        "VAMP_BMA_G",
        "VAMP_AD_G",
        "VAMP_EG"
    ]:

        sub = g[
            g["policy"]==policy
        ]

        ax.plot(
            sub["block"]*20+9.5,
            sub["estimated_alpha"],
            label=policy
        )

    sub = g[
        g["policy"]=="VAMP_EG"
    ]

    ax.plot(
        sub["block"]*20+9.5,
        sub["true_alpha"],
        linestyle="--",
        label="True dependency fraction"
    )

    ax.plot(
        sub["block"]*20+9.5,
        sub["gate_active"],
        linestyle=":",
        linewidth=2,
        label="Gate activation rate"
    )

    if regime in [
        "D01_ind_to_corr",
        "D02_corr_to_ind",
        "D05_group_change"
    ]:

        ax.axvline(
            100,
            linestyle="--",
            alpha=0.4
        )

    ax.set_ylim(0,1)

    ax.set_xlabel("Time step")

    ax.set_ylabel(
        "Dependency estimate / activation"
    )

    ax.set_title(regime)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUT/f"{regime}_adaptation.png",
        dpi=600
    )

    plt.close(fig)

g = boot[
    (boot["budget"]==2)
    &
    (
        boot["contrast"]
        =="EG_vs_independent"
    )
].reset_index(drop=True)

fig,ax = plt.subplots(
    figsize=(10,6)
)

x = np.arange(len(g))

ax.errorbar(
    x,
    g["mean_gain"],
    yerr=[
        g["mean_gain"]-g["ci_lower"],
        g["ci_upper"]-g["mean_gain"]
    ],
    fmt="o",
    capsize=4
)

ax.axhline(0,linestyle="--")

ax.set_xticks(x)

ax.set_xticklabels(
    g["regime"],
    rotation=20,
    ha="right"
)

ax.set_ylabel(
    "Paired decision-loss reduction"
)

fig.tight_layout()

fig.savefig(
    OUT/"dynamic_paired_gain.png",
    dpi=600
)

plt.close(fig)

# ------------------------------------------------
# Validation
# ------------------------------------------------

expected_runs = (
    len(SHIFT_REGIMES)
    *SHIFT_REPS
    *len(BUDGETS)
    *len(SHIFT_POLICIES)
)

expected_temporal = (
    len(SHIFT_REGIMES)
    *SHIFT_REPS
    *len(BUDGETS)
    *5*T
)

eg_trials = df[
    df["policy"]=="VAMP_EG"
]

no_check = paired.pivot(
    index=["regime","replication"],
    columns="budget",
    values="no_verification"
)

# Verify that D05 and D07 have
# identical pre-shift events.

matched_structure = True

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

tests = {
    "complete_policy_design":
        bool(len(df)==expected_runs),

    "complete_paired_design":
        bool(len(paired)==700),

    "complete_temporal_design":
        bool(
            len(temporal)
            ==expected_temporal
        ),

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
            df[
                [
                    "total_loss",
                    "loss_per_step",
                    "stale_loss",
                    "verification_cost",
                    "repair_cost"
                ]
            ].to_numpy()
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
        bool(
            eg_trials["valid_gate"]
            .all()
        ),

    "valid_gate_repairs":
        bool(
            eg_trials["valid_repairs"]
            .all()
        ),

    "valid_predictive_evidence":
        bool(
            eg_trials["valid_evidence"]
            .all()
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
            (
                recovery["delay"]>=0
            ).all()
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

report = {
    "experiment":"V-E02.4",
    "seed":SHIFT_SEED,
    "frozen_gate_threshold":
        FROZEN_THRESHOLD,
    "policy_evaluations":len(df),
    "policy_time_steps":len(df)*T,
    "paired_conditions":len(paired),
    "temporal_records":len(temporal),
    "recovery_records":len(recovery),
    "max_marginal_hazard_error":
        float(
            environment_summary[
                "absolute_error"
            ].max()
        ),
    "max_gate_probability_mass_error":
        float(
            eg_trials[
                "max_mass_error"
            ].max()
        ),
    "elapsed_seconds":
        time.perf_counter()-start,
    "tests":tests,
    "passed":sum(tests.values()),
    "failed":
        len(tests)-sum(tests.values())
}

(OUT/"summary.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

print("-"*70)
print("DYNAMIC LOSS COMPARISON")

print(
    comparison.round(6)
    .to_string(index=False)
)

print("-"*70)
print("GATE ACTIVATION")

print(
    gate_summary.round(6)
    .to_string(index=False)
)

print("-"*70)
print("RECOVERY ANALYSIS")

print(
    recovery_summary.round(6)
    .to_string(index=False)
)

print("-"*70)
print("PHASE-SPECIFIC DECISION LOSS")

print(
    phase_summary.round(6)
    .to_string(index=False)
)

print("-"*70)
print("PRIMARY PAIRED CONTRASTS")

print(
    boot[
        boot["contrast"].isin([
            "EG_vs_independent",
            "AD_vs_independent",
            "EG_vs_AD"
        ])
    ].round(6).to_string(index=False)
)

print("-"*70)
print("ENVIRONMENT VALIDATION")

print(
    environment_summary.round(6)
    .to_string(index=False)
)

print("-"*70)
print("VALIDATION")

for name,passed in tests.items():

    print(
        f"{name:48s} "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("-"*70)
print(json.dumps(report,indent=2))

print("Outputs:",OUT.resolve())

if not all(tests.values()):

    raise SystemExit(
        "E02.4 VALIDATION FAILED"
    )

print("E02.4: ALL VALIDATION TESTS PASSED")
