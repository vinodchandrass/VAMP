import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the validated E02.3B functions
# without executing its main experiment.

source = Path(
    "V1/scripts/E02_3B_adaptive_lookahead.py"
).read_text(encoding="utf-8-sig")

marker = "# Pre-execution analytical checks"

assert marker in source

exec(
    compile(
        source.split(marker,1)[0],
        "E02_3B_definitions",
        "exec"
    ),
    globals()
)

OUT = Path("V1/results/E02_3C")
OUT.mkdir(parents=True,exist_ok=True)

DEV_SEED = 20261216
TEST_SEED = 20261217

DEV_REPS = 15
TEST_REPS = 50

THRESHOLDS = [0.0,1.0,2.0,4.0]

DISCOUNT = 0.98
MIN_ALPHA = 0.25
MIN_OBSERVATIONS = 20

POLICIES_EG = [
    "Independent_G",
    "VAMP_BMA_G",
    "VAMP_AD_G",
    "VAMP_EG",
    "expected_loss",
    "no_verification",
    "VAMP_D_greedy",
    "Informed_G"
]

def scenario_for(seed,regime,rep):

    global SEED

    old_seed = SEED

    try:

        SEED = seed

        return make_scenario(
            regime,rep
        )

    finally:

        SEED = old_seed

def run_gated(
    scenario,budget,threshold
):

    independent = np.zeros(
        (1,G,S)
    )

    dependent = np.zeros(
        (len(ALPHAS),G,S)
    )

    independent[:,:,0] = 1.0
    dependent[:,:,0] = 1.0

    wi = np.ones(1)

    wd = np.full(
        len(ALPHAS),
        1/len(ALPHAS)
    )

    state = np.zeros(
        N,dtype=bool
    )

    auxiliary = np.zeros(N)

    h = H0

    ew_num = 20*H0
    ew_den = 20.0

    score = 0.0
    observations = 0

    R = scenario["repair_cost"]
    C = scenario["verification_cost"]

    totals = {
        "stale_loss":0.0,
        "verification_cost":0.0,
        "repair_cost":0.0,
        "checks":0,
        "repairs":0,
        "stale_reuses":0,
        "unnecessary_repairs":0,
        "off_task_checks":0,
        "dependency_steps":0,
        "dependency_checks":0,
        "gate_switches":0,
        "brier_sum":0.0
    }

    trace = []

    previous_gate = False

    max_mass_error = 0.0

    valid_budget = True
    valid_repairs = True
    valid_gate = True
    valid_probabilities = True
    valid_evidence = True

    planning_seconds = 0.0

    for t in range(T):

        state |= scenario[
            "drift_events"
        ][t]

        mi = model_matrices(
            h,np.array([0.0])
        )

        md = model_matrices(
            h,ALPHAS
        )

        independent = np.einsum(
            "hgs,hsk->hgk",
            independent,mi
        )

        dependent = np.einsum(
            "hgs,hsk->hgk",
            dependent,md
        )

        wd = (
            (1-FORGETTING)*wd
            +FORGETTING/len(wd)
        )

        previous_auxiliary = (
            auxiliary.copy()
        )

        auxiliary += (
            (1-auxiliary)*h
        )

        score *= DISCOUNT

        alpha = float(wd@ALPHAS)

        # Gate is determined before
        # receiving current-step outcomes.

        gate = bool(
            score>threshold
            and alpha>MIN_ALPHA
            and observations>=MIN_OBSERVATIONS
        )

        valid_gate &= bool(
            not gate
            or (
                score>threshold
                and alpha>MIN_ALPHA
                and observations>=MIN_OBSERVATIONS
            )
        )

        totals["dependency_steps"] += int(
            gate
        )

        totals["gate_switches"] += int(
            gate!=previous_gate
        )

        previous_gate = gate

        task = scenario["tasks"][t]
        L = scenario["stale_loss"][t]

        available = list(range(N))

        checked = []

        step_verify = 0.0

        hazard_num = 0.0
        hazard_den = 0.0

        for step in range(budget):

            d,w = (
                (dependent,wd)
                if gate
                else (independent,wi)
            )

            start_plan = (
                time.perf_counter()
            )

            item,gain = choose(
                d,w,task,L,R,C,
                available,1
            )

            planning_seconds += (
                time.perf_counter()
                -start_plan
            )

            if item is None:
                break

            assert item not in checked

            checked.append(item)
            available.remove(item)

            positive_probability = (
                SE if state[item]
                else 1-SP
            )

            y = int(
                scenario[
                    "verifier_uniform"
                ][t,item]
                <positive_probability
            )

            # Both models observe the
            # same selected evidence.

            independent,wi,pi = posterior(
                independent,wi,item,y
            )

            dependent,wd,pd_ = posterior(
                dependent,wd,item,y
            )

            valid_evidence &= bool(
                0<pi<=1+1e-9
                and 0<pd_<=1+1e-9
            )

            score += float(
                np.log(max(pd_,EPS))
                -np.log(max(pi,EPS))
            )

            observations += 1

            num,den = update_hazard_stats(
                previous_auxiliary[item],
                y,h
            )

            hazard_num += num
            hazard_den += den

            l1 = SE if y==1 else 1-SE
            l0 = 1-SP if y==1 else SP

            p_aux = auxiliary[item]

            auxiliary[item] = (
                p_aux*l1
                /max(
                    p_aux*l1
                    +(1-p_aux)*l0,
                    EPS
                )
            )

            step_verify += C[item]

            totals["off_task_checks"] += int(
                item not in task
            )

            totals["dependency_checks"] += int(
                gate
            )

        valid_budget &= bool(
            len(checked)<=budget
        )

        d,w = (
            (dependent,wd)
            if gate
            else (independent,wi)
        )

        p = mixture_marginals(
            d,w
        )

        valid_probabilities &= bool(
            np.isfinite(p).all()
            and p.min()>=-1e-9
            and p.max()<=1+1e-9
        )

        repair = np.zeros(
            N,dtype=bool
        )

        repair[task] = (
            p[task]*L[task]>R[task]
        )

        reuse = np.zeros(
            N,dtype=bool
        )

        reuse[task] = (
            ~repair[task]
        )

        stale_reuse = reuse&state

        unnecessary = repair&(~state)

        step_stale = float(
            L[stale_reuse].sum()
        )

        step_repair = float(
            R[repair].sum()
        )

        brier = float(np.mean(
            (p-state.astype(float))**2
        ))

        totals["stale_loss"] += step_stale

        totals["verification_cost"] += (
            step_verify
        )

        totals["repair_cost"] += step_repair

        totals["checks"] += len(checked)

        totals["repairs"] += int(
            repair.sum()
        )

        totals["stale_reuses"] += int(
            stale_reuse.sum()
        )

        totals["unnecessary_repairs"] += int(
            unnecessary.sum()
        )

        totals["brier_sum"] += brier

        trace.append({
            "time":t,
            "total_loss":
                step_stale
                +step_verify
                +step_repair,
            "checks":len(checked),
            "repairs":int(repair.sum()),
            "stale_reuses":
                int(stale_reuse.sum()),
            "gate_active":int(gate),
            "evidence_score":score,
            "estimated_alpha":
                float(wd@ALPHAS),
            "estimated_hazard":h,
            "brier":brier
        })

        # Both models receive the same
        # policy-dependent repair updates.

        before_repair = state.copy()

        state[repair] = False

        auxiliary[repair] = 0.0

        independent = reset_models(
            independent,repair
        )

        dependent = reset_models(
            dependent,repair
        )

        valid_repairs &= bool(
            np.array_equal(
                state,
                before_repair&(~repair)
            )
            and np.allclose(
                mixture_marginals(
                    independent,wi
                )[repair],0
            )
            and np.allclose(
                mixture_marginals(
                    dependent,wd
                )[repair],0
            )
        )

        if checked:

            ew_num = (
                (1-EWMA_RATE)*ew_num
                +EWMA_RATE*hazard_num
            )

            ew_den = (
                (1-EWMA_RATE)*ew_den
                +EWMA_RATE*hazard_den
            )

            h = float(np.clip(
                ew_num/max(ew_den,EPS),
                0.0001,0.20
            ))

        max_mass_error = max(
            max_mass_error,
            float(np.max(np.abs(
                independent.sum(axis=2)-1
            ))),
            float(np.max(np.abs(
                dependent.sum(axis=2)-1
            ))),
            abs(wd.sum()-1),
            abs(wi.sum()-1)
        )

    total_loss = (
        totals["stale_loss"]
        +totals["verification_cost"]
        +totals["repair_cost"]
    )

    result = {
        **totals,
        "total_loss":total_loss,
        "loss_per_step":total_loss/T,
        "mean_brier":
            totals["brier_sum"]/T,
        "gate_activation_rate":
            totals["dependency_steps"]/T,
        "final_evidence_score":score,
        "final_alpha":float(wd@ALPHAS),
        "planning_seconds":
            planning_seconds,
        "max_mass_error":
            max_mass_error,
        "valid_budget":valid_budget,
        "valid_repairs":valid_repairs,
        "valid_gate":valid_gate,
        "valid_probabilities":
            valid_probabilities,
        "valid_evidence":
            valid_evidence
    }

    return result,trace

def evaluate_policy(
    policy,budget,scenario,threshold
):

    if policy=="VAMP_EG":

        return run_gated(
            scenario,budget,threshold
        )

    if policy in [
        "Independent_G",
        "VAMP_BMA_G",
        "VAMP_AD_G",
        "Informed_G"
    ]:

        return run_policy(
            policy,budget,scenario
        )

    return simulate(
        policy,budget,scenario
    )

print("="*70)
print("VAMP V1 - E02.3C EVIDENCE GATING")
print("="*70)

start = time.perf_counter()

# ------------------------------------------------
# Stage 1: Separate development scenarios
# ------------------------------------------------

development = []

print("DEVELOPMENT PHASE")

for regime in REGIMES:

    for rep in range(DEV_REPS):

        scenario = scenario_for(
            DEV_SEED,regime,rep
        )

        for budget in BUDGETS:

            baseline,_ = run_policy(
                "Independent_G",
                budget,scenario
            )

            for threshold in THRESHOLDS:

                result,_ = run_gated(
                    scenario,
                    budget,
                    threshold
                )

                development.append({
                    "regime":regime,
                    "replication":rep,
                    "budget":budget,
                    "threshold":threshold,
                    "loss_per_step":
                        result["loss_per_step"],
                    "independent_loss":
                        baseline["loss_per_step"],
                    "gate_activation_rate":
                        result["gate_activation_rate"]
                })

    print(
        f"Development {regime}: complete",
        flush=True
    )

dev = pd.DataFrame(
    development
)

dev["relative_excess_loss"] = (
    (
        dev["loss_per_step"]
        -dev["independent_loss"]
    )
    /dev["independent_loss"].clip(
        lower=EPS
    )
)

dev.to_csv(
    OUT/"development_results.csv",
    index=False
)

selection = dev.groupby(
    "threshold"
).agg(
    mean_relative_excess_loss=(
        "relative_excess_loss","mean"
    ),
    mean_loss=(
        "loss_per_step","mean"
    ),
    mean_activation=(
        "gate_activation_rate","mean"
    )
).reset_index()

selection = selection.sort_values(
    [
        "mean_relative_excess_loss",
        "threshold"
    ],
    ascending=[True,False]
)

FROZEN_THRESHOLD = float(
    selection.iloc[0]["threshold"]
)

selection.to_csv(
    OUT/"threshold_selection.csv",
    index=False
)

protocol = {
    "development_seed":DEV_SEED,
    "evaluation_seed":TEST_SEED,
    "development_replications":
        DEV_REPS,
    "evaluation_replications":
        TEST_REPS,
    "candidate_thresholds":THRESHOLDS,
    "frozen_threshold":
        FROZEN_THRESHOLD,
    "minimum_alpha":MIN_ALPHA,
    "minimum_observations":
        MIN_OBSERVATIONS,
    "discount":DISCOUNT,
    "selection_objective":
        "mean relative excess loss",
    "policies":POLICIES_EG
}

(OUT/"frozen_protocol.json").write_text(
    json.dumps(protocol,indent=2),
    encoding="utf-8"
)

print("-"*70)
print("THRESHOLD SELECTION")

print(
    selection.round(6)
    .to_string(index=False)
)

print(
    "FROZEN THRESHOLD:",
    FROZEN_THRESHOLD
)

# ------------------------------------------------
# Stage 2: Fresh evaluation scenarios
# ------------------------------------------------

rows = []
temporal_rows = []

print("-"*70)
print("EVALUATION PHASE")

for regime in REGIMES:

    for rep in range(TEST_REPS):

        scenario = scenario_for(
            TEST_SEED,regime,rep
        )

        for budget in BUDGETS:

            for policy in POLICIES_EG:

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

                if policy=="VAMP_EG":

                    tr = pd.DataFrame(trace)

                    tr["block"] = (
                        tr["time"]//20
                    )

                    grouped = tr.groupby(
                        "block"
                    ).mean(
                        numeric_only=True
                    ).reset_index()

                    for record in grouped.to_dict(
                        orient="records"
                    ):

                        temporal_rows.append({
                            "regime":regime,
                            "replication":rep,
                            "budget":budget,
                            **record
                        })

        if (rep+1)%10==0:

            print(
                f"{regime:20s} "
                f"{rep+1}/{TEST_REPS}",
                flush=True
            )

    pd.DataFrame(rows).to_csv(
        OUT/"checkpoint_trials.csv",
        index=False
    )

    pd.DataFrame(temporal_rows).to_csv(
        OUT/"checkpoint_temporal.csv",
        index=False
    )

df = pd.DataFrame(rows)

temporal = pd.DataFrame(
    temporal_rows
)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

temporal.to_csv(
    OUT/"temporal_results.csv",
    index=False
)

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

BASELINES = [
    p for p in POLICIES_EG
    if p!="VAMP_EG"
]

for baseline in BASELINES:

    paired["EG_vs_"+baseline] = (
        paired[baseline]
        -paired["VAMP_EG"]
    )

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

rng = np.random.default_rng(
    TEST_SEED+1
)

bootstrap = []

for (regime,budget),group in (
    paired.groupby(
        ["regime","budget"]
    )
):

    for baseline in BASELINES:

        x = group[
            "EG_vs_"+baseline
        ].to_numpy()

        idx = rng.integers(
            0,len(x),
            size=(2000,len(x))
        )

        means = x[idx].mean(
            axis=1
        )

        bootstrap.append({
            "regime":regime,
            "budget":budget,
            "baseline":baseline,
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

boot = pd.DataFrame(
    bootstrap
)

boot.to_csv(
    OUT/"paired_bootstrap.csv",
    index=False
)

eg = df[
    df["policy"]=="VAMP_EG"
].copy()

gate_summary = eg.groupby(
    ["regime","budget"]
)[
    [
        "gate_activation_rate",
        "gate_switches",
        "dependency_checks",
        "final_alpha",
        "final_evidence_score",
        "checks",
        "stale_reuses"
    ]
].mean().reset_index()

gate_summary.to_csv(
    OUT/"gate_summary.csv",
    index=False
)

# ------------------------------------------------
# Figures
# ------------------------------------------------

g = comparison[
    comparison["budget"]==2
]

ax = g.set_index(
    "regime"
)[
    [
        "Independent_G",
        "VAMP_BMA_G",
        "VAMP_AD_G",
        "VAMP_EG",
        "expected_loss",
        "Informed_G"
    ]
].plot(
    kind="bar",
    figsize=(13,6)
)

ax.set_ylabel(
    "Mean decision loss per step"
)

ax.set_xlabel("Environment")
ax.legend(fontsize=8)

plt.xticks(rotation=15,ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"evidence_gated_comparison.png",
    dpi=600
)

plt.close()

g = gate_summary.pivot(
    index="regime",
    columns="budget",
    values="gate_activation_rate"
)

ax = g.plot(
    kind="bar",
    figsize=(10,5)
)

ax.set_ylabel(
    "Dependency gate activation rate"
)

ax.set_ylim(0,1)

plt.xticks(rotation=15,ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"gate_activation.png",
    dpi=600
)

plt.close()

g = temporal[
    temporal["budget"]==2
].groupby(
    ["regime","block"]
)["evidence_score"].mean().reset_index()

fig,ax = plt.subplots(
    figsize=(11,6)
)

for regime,group in g.groupby(
    "regime"
):

    ax.plot(
        group["block"]*20+9.5,
        group["evidence_score"],
        label=regime
    )

ax.axhline(
    FROZEN_THRESHOLD,
    linestyle="--",
    label="Frozen threshold"
)

ax.set_xlabel("Time step")
ax.set_ylabel("Discounted predictive evidence")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT/"predictive_evidence.png",
    dpi=600
)

plt.close(fig)

g = boot[
    (boot["budget"]==2)
    &
    (
        boot["baseline"]
        =="Independent_G"
    )
].reset_index(drop=True)

fig,ax = plt.subplots(
    figsize=(9,5)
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
    rotation=15,
    ha="right"
)

ax.set_ylabel(
    "Paired loss reduction per step"
)

fig.tight_layout()

fig.savefig(
    OUT/"paired_evidence_gate_gain.png",
    dpi=600
)

plt.close(fig)

# ------------------------------------------------
# Validation
# ------------------------------------------------

# A permanently closed gate must reproduce
# the adaptive independent policy.

fallback_errors = []

for regime in REGIMES:

    scenario = scenario_for(
        TEST_SEED+99,
        regime,0
    )

    for budget in BUDGETS:

        fallback,_ = run_gated(
            scenario,budget,
            float("inf")
        )

        baseline,_ = run_policy(
            "Independent_G",
            budget,scenario
        )

        fallback_errors.append(
            abs(
                fallback["total_loss"]
                -baseline["total_loss"]
            )
        )

expected_dev = (
    len(REGIMES)
    *DEV_REPS
    *len(BUDGETS)
    *len(THRESHOLDS)
)

expected_eval = (
    len(REGIMES)
    *TEST_REPS
    *len(BUDGETS)
    *len(POLICIES_EG)
)

tests = {
    "complete_development_design":
        bool(len(dev)==expected_dev),

    "complete_evaluation_design":
        bool(len(df)==expected_eval),

    "complete_paired_design":
        bool(len(paired)==500),

    "complete_temporal_design":
        bool(len(temporal)==5000),

    "complete_bootstrap_design":
        bool(len(boot)==70),

    "separate_development_evaluation_seeds":
        bool(DEV_SEED!=TEST_SEED),

    "frozen_threshold_valid":
        bool(
            FROZEN_THRESHOLD
            in THRESHOLDS
        ),

    "unique_evaluation_records":
        bool(not df.duplicated([
            "regime",
            "replication",
            "budget",
            "policy"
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

    "valid_verification_budget":
        bool(
            (
                df["checks"]
                <=df["budget"]*T
            ).all()
        ),

    "valid_gate_budget":
        bool(eg["valid_budget"].all()),

    "correct_gate_repairs":
        bool(eg["valid_repairs"].all()),

    "valid_gate_conditions":
        bool(eg["valid_gate"].all()),

    "valid_probabilities":
        bool(
            eg["valid_probabilities"]
            .all()
        ),

    "valid_predictive_evidence":
        bool(eg["valid_evidence"].all()),

    "normalised_beliefs":
        bool(
            eg["max_mass_error"].max()
            <1e-9
        ),

    "valid_activation_rates":
        bool(
            eg["gate_activation_rate"]
            .between(0,1).all()
        ),

    "valid_dependency_checks":
        bool(
            (
                eg["dependency_checks"]
                <=eg["checks"]
            ).all()
        ),

    "valid_brier_scores":
        bool(
            df["mean_brier"]
            .between(0,1).all()
        ),

    "closed_gate_independent_equivalence":
        bool(max(fallback_errors)<1e-7)
}

report = {
    "experiment":"V-E02.3C",
    "development_seed":DEV_SEED,
    "evaluation_seed":TEST_SEED,
    "frozen_threshold":
        FROZEN_THRESHOLD,
    "development_evaluations":len(dev),
    "evaluation_policy_runs":len(df),
    "evaluation_time_steps":len(df)*T,
    "paired_conditions":len(paired),
    "max_fallback_error":
        max(fallback_errors),
    "max_probability_mass_error":
        float(
            eg["max_mass_error"].max()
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
print("LOSS COMPARISON")

print(
    comparison.round(6)
    .to_string(index=False)
)

print("-"*70)
print("GATE ACTIVATION SUMMARY")

print(
    gate_summary.round(6)
    .to_string(index=False)
)

print("-"*70)
print("PRIMARY PAIRED CONTRASTS")

print(
    boot[
        boot["baseline"].isin([
            "Independent_G",
            "VAMP_AD_G",
            "expected_loss"
        ])
    ].round(6).to_string(index=False)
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
        "E02.3C VALIDATION FAILED"
    )

print("E02.3C: ALL VALIDATION TESTS PASSED")
