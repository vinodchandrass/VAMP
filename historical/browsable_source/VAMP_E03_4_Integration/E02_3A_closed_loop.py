import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("V1/results/E02_3A")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261215

N = 10
G = 2
K = 5
S = 2**K

T = 200
REPS = 30
TASK_SIZE = 3

BUDGETS = [1, 2]

SE = 0.90
SP = 0.95

EPS = 1e-12

REGIMES = [
    "stationary_low",
    "stationary_high",
    "abrupt",
    "correlated_low",
    "correlated_high"
]

POLICIES = [
    "no_verification",
    "random",
    "age",
    "probability",
    "expected_loss",
    "independent_VOI",
    "VAMP_D_greedy",
    "informed_VOI"
]

STATES = (
    (
        np.arange(S)[:, None]
        >> np.arange(K)
    ) & 1
).astype(float)

FULL = S-1
BITS = 2**np.arange(K)

OLD = STATES[:, None, :]
NEW = STATES[None, :, :]

ALLOWED = np.all(
    NEW >= OLD,
    axis=2
)

NEW_INVALID = np.sum(
    (OLD == 0) & (NEW == 1),
    axis=2
)

REMAIN_VALID = np.sum(
    (OLD == 0) & (NEW == 0),
    axis=2
)

RESET_MAPS = np.array([
    np.arange(S) & (FULL ^ mask)
    for mask in range(S)
])

GROUP_ID = np.repeat(
    np.arange(G), K
)

LIKELIHOOD = np.zeros(
    (K,2,S)
)

for i in range(K):

    LIKELIHOOD[i,1] = np.where(
        STATES[:,i] == 1,
        SE, 1-SP
    )

    LIKELIHOOD[i,0] = np.where(
        STATES[:,i] == 1,
        1-SE, SP
    )

def transition_matrix(h,g):

    matrix = (
        (1-g)
        *np.power(h,NEW_INVALID)
        *np.power(1-h,REMAIN_VALID)
        *ALLOWED
    )

    matrix[:,FULL] += g

    return matrix

def hazard_components(marginal,alpha):

    shared = marginal*alpha

    local = (
        (marginal-shared)
        /(1-shared)
    )

    return local,shared

def environment(regime,t):

    if regime == "stationary_low":

        marginal = 0.005
        alpha = 0.0

    elif regime == "stationary_high":

        marginal = 0.04
        alpha = 0.0

    elif regime == "abrupt":

        marginal = (
            0.005 if t<T//2
            else 0.04
        )

        alpha = 0.0

    elif regime == "correlated_low":

        marginal = 0.005
        alpha = 0.85

    else:

        marginal = 0.04
        alpha = 0.85

    return hazard_components(
        marginal,alpha
    )

def make_scenario(regime,rep):

    rid = REGIMES.index(regime)

    rng = np.random.default_rng(
        np.random.SeedSequence([
            SEED,rid,rep
        ])
    )

    # Common exogenous random numbers.
    # Every policy receives the same
    # environmental shocks and tasks.

    local_uniform = rng.random(
        (T,N)
    )

    shared_uniform = rng.random(
        (T,G)
    )

    verifier_uniform = rng.random(
        (T,N)
    )

    random_priority = rng.random(
        (T,N)
    )

    tasks = np.array([
        rng.choice(
            N,
            size=TASK_SIZE,
            replace=False
        )
        for _ in range(T)
    ])

    stale_loss = rng.uniform(
        30,150,
        size=(T,N)
    )

    repair_cost = rng.uniform(
        5,35,
        size=N
    )

    verification_cost = rng.uniform(
        1,8,
        size=N
    )

    hazards = np.array([
        environment(regime,t)
        for t in range(T)
    ])

    local_events = (
        local_uniform
        <hazards[:,0,None]
    )

    shared_events = (
        shared_uniform
        <hazards[:,1,None]
    )

    drift_events = (
        local_events
        |shared_events[:,GROUP_ID]
    )

    return {
        "tasks":tasks,
        "stale_loss":stale_loss,
        "repair_cost":repair_cost,
        "verification_cost":
            verification_cost,
        "verifier_uniform":
            verifier_uniform,
        "random_priority":
            random_priority,
        "hazards":hazards,
        "drift_events":drift_events
    }

def marginals(belief):

    return (
        belief@STATES
    ).reshape(N)

def risk(belief,task,L,R):

    p = marginals(belief)

    return float(
        np.minimum(
            p[task]*L[task],
            R[task]
        ).sum()
    )

def observe(belief,item,y):

    group = item//K
    local = item%K

    updated = belief.copy()

    unnormalised = (
        belief[group]
        *LIKELIHOOD[local,y]
    )

    evidence = float(
        unnormalised.sum()
    )

    if evidence <= 0:

        raise RuntimeError(
            "Invalid observation evidence"
        )

    updated[group] = (
        unnormalised/evidence
    )

    return updated,evidence

def verification_value(
    belief,item,task,L,R,C
):

    current = risk(
        belief,task,L,R
    )

    expected = 0.0

    for y in [0,1]:

        posterior,prob = observe(
            belief,item,y
        )

        expected += prob*risk(
            posterior,task,L,R
        )

    return (
        current-expected-C[item]
    )

def choose_target(
    policy,belief,age,
    task,checked,L,R,C,
    random_priority
):

    available_task = [
        int(i) for i in task
        if i not in checked
    ]

    if policy == "no_verification":

        return None

    if policy == "random":

        if not available_task:
            return None

        return max(
            available_task,
            key=lambda i:
                random_priority[i]
        )

    if policy == "age":

        if not available_task:
            return None

        return max(
            available_task,
            key=lambda i: age[i]
        )

    p = marginals(belief)

    if policy == "probability":

        if not available_task:
            return None

        return max(
            available_task,
            key=lambda i:p[i]
        )

    if policy == "expected_loss":

        if not available_task:
            return None

        return max(
            available_task,
            key=lambda i:p[i]*L[i]
        )

    # Independent and dependency-aware
    # VOI policies have the same candidate
    # set, including non-task memories.

    available = [
        i for i in range(N)
        if i not in checked
    ]

    if not available:
        return None

    values = [
        verification_value(
            belief,i,task,L,R,C
        )
        for i in available
    ]

    best = int(np.argmax(values))

    if values[best] <= EPS:

        return None

    return available[best]

def reset_belief(belief,repair):

    updated = belief.copy()

    for group in range(G):

        sl = slice(
            group*K,
            (group+1)*K
        )

        mask = int(
            np.sum(
                repair[sl].astype(int)
                *BITS
            )
        )

        if mask:

            updated[group] = (
                np.bincount(
                    RESET_MAPS[mask],
                    weights=belief[group],
                    minlength=S
                )
            )

    return updated

def simulate(
    policy,budget,scenario
):

    state = np.zeros(
        N,dtype=bool
    )

    belief = np.zeros(
        (G,S)
    )

    belief[:,0] = 1.0

    age = np.zeros(
        N,dtype=int
    )

    R = scenario["repair_cost"]
    C = scenario["verification_cost"]

    # Fixed deployable model assumptions.
    # These are deliberately not supplied
    # with the true environmental hazard.

    assumed_hazard = 0.01804

    assumed_alpha = (
        0.50
        if policy=="VAMP_D_greedy"
        else 0.0
    )

    h,g = hazard_components(
        assumed_hazard,
        assumed_alpha
    )

    fixed_matrix = transition_matrix(
        h,g
    )

    totals = {
        "stale_loss":0.0,
        "verification_cost":0.0,
        "repair_cost":0.0,
        "checks":0,
        "repairs":0,
        "stale_reuses":0,
        "unnecessary_repairs":0,
        "off_task_checks":0,
        "invalidity_sum":0.0,
        "brier_sum":0.0
    }

    trace = []

    max_mass_error = 0.0

    valid_budget = True
    valid_repairs = True
    unique_checks = True
    valid_state_transition = True

    for t in range(T):

        # Ground-truth environment:
        # invalidity persists until repair.

        previous_state = state.copy()

        state |= scenario[
            "drift_events"
        ][t]

        expected_state = (
            previous_state
            |scenario["drift_events"][t]
        )

        valid_state_transition &= bool(
            np.array_equal(
                state,expected_state
            )
        )

        age += 1

        if policy=="informed_VOI":

            h,g = scenario["hazards"][t]

            matrix = transition_matrix(
                h,g
            )

        else:

            matrix = fixed_matrix

        belief = belief@matrix

        task = scenario["tasks"][t]
        L = scenario["stale_loss"][t]

        checked = set()

        step_check_cost = 0.0
        step_off_task = 0

        for _ in range(budget):

            item = choose_target(
                policy,
                belief,
                age,
                task,
                checked,
                L,R,C,
                scenario[
                    "random_priority"
                ][t]
            )

            if item is None:
                break

            if item in checked:

                unique_checks = False

                raise RuntimeError(
                    "Repeated verification"
                )

            checked.add(item)

            # The environment exposes only
            # the selected noisy observation.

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

            belief,_ = observe(
                belief,item,y
            )

            step_check_cost += C[item]

            step_off_task += int(
                item not in task
            )

        valid_budget &= bool(
            len(checked)<=budget
        )

        # Task decisions use posterior
        # beliefs, never hidden validity.

        p = marginals(belief)

        repair = np.zeros(
            N,dtype=bool
        )

        repair[task] = (
            p[task]*L[task]
            >R[task]
        )

        reuse = np.zeros(
            N,dtype=bool
        )

        reuse[task] = (
            ~repair[task]
        )

        stale_reuse = (
            reuse & state
        )

        unnecessary_repair = (
            repair & (~state)
        )

        step_stale_loss = float(
            L[stale_reuse].sum()
        )

        step_repair_cost = float(
            R[repair].sum()
        )

        step_total = (
            step_stale_loss
            +step_check_cost
            +step_repair_cost
        )

        brier = float(
            np.mean(
                (p-state.astype(float))**2
            )
        )

        totals["stale_loss"] += (
            step_stale_loss
        )

        totals["verification_cost"] += (
            step_check_cost
        )

        totals["repair_cost"] += (
            step_repair_cost
        )

        totals["checks"] += len(
            checked
        )

        totals["repairs"] += int(
            repair.sum()
        )

        totals["stale_reuses"] += int(
            stale_reuse.sum()
        )

        totals[
            "unnecessary_repairs"
        ] += int(
            unnecessary_repair.sum()
        )

        totals["off_task_checks"] += (
            step_off_task
        )

        totals["invalidity_sum"] += (
            state.mean()
        )

        totals["brier_sum"] += brier

        # Successful repair changes
        # subsequent physical validity.

        before_repair = state.copy()

        state[repair] = False

        age[repair] = 0

        belief = reset_belief(
            belief,repair
        )

        expected_after_repair = (
            before_repair & (~repair)
        )

        valid_repairs &= bool(
            np.array_equal(
                state,
                expected_after_repair
            )
        )

        valid_repairs &= bool(
            np.allclose(
                marginals(belief)[repair],
                0
            )
        )

        max_mass_error = max(
            max_mass_error,
            float(np.max(np.abs(
                belief.sum(axis=1)-1
            )))
        )

        trace.append({
            "time":t,
            "total_loss":step_total,
            "stale_loss":
                step_stale_loss,
            "verification_cost":
                step_check_cost,
            "repair_cost":
                step_repair_cost,
            "checks":len(checked),
            "repairs":int(repair.sum()),
            "stale_reuses":
                int(stale_reuse.sum()),
            "brier":brier
        })

    total_loss = (
        totals["stale_loss"]
        +totals["verification_cost"]
        +totals["repair_cost"]
    )

    result = {
        **totals,
        "total_loss":total_loss,
        "loss_per_step":
            total_loss/T,
        "mean_invalidity":
            totals["invalidity_sum"]/T,
        "mean_brier":
            totals["brier_sum"]/T,
        "max_mass_error":
            max_mass_error,
        "valid_budget":
            valid_budget,
        "valid_repairs":
            valid_repairs,
        "unique_checks":
            unique_checks,
        "valid_state_transition":
            valid_state_transition
    }

    return result,trace

print("="*70)
print("VAMP V1 - E02.3A CLOSED-LOOP DECISIONS")
print("="*70)

start = time.perf_counter()

rows = []
temporal_rows = []

for regime in REGIMES:

    for rep in range(REPS):

        scenario = make_scenario(
            regime,rep
        )

        for budget in BUDGETS:

            for policy in POLICIES:

                result,trace = simulate(
                    policy,
                    budget,
                    scenario
                )

                rows.append({
                    "regime":regime,
                    "replication":rep,
                    "budget":budget,
                    "policy":policy,
                    **result
                })

                # Save 20-step aggregates.

                trace = pd.DataFrame(
                    trace
                )

                trace["block"] = (
                    trace["time"]//20
                )

                grouped = trace.groupby(
                    "block"
                )[
                    [
                        "total_loss",
                        "stale_loss",
                        "verification_cost",
                        "repair_cost",
                        "checks",
                        "repairs",
                        "stale_reuses",
                        "brier"
                    ]
                ].mean().reset_index()

                for record in (
                    grouped.to_dict(
                        orient="records"
                    )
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
                f"{regime:20s} "
                f"{rep+1}/{REPS}"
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
        "unnecessary_repairs",
        "off_task_checks",
        "mean_invalidity",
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
    "VAMP_vs_independent":
        "independent_VOI",
    "VAMP_vs_random":
        "random",
    "VAMP_vs_age":
        "age",
    "VAMP_vs_no_verification":
        "no_verification"
}

for contrast,baseline in (
    CONTRASTS.items()
):

    paired[contrast] = (
        paired[baseline]
        -paired["VAMP_D_greedy"]
    )

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

rng = np.random.default_rng(
    SEED+1
)

bootstrap = []

for (regime,budget),group in (
    paired.groupby(
        ["regime","budget"]
    )
):

    for contrast in CONTRASTS:

        x = group[
            contrast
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
            "contrast":contrast,
            "mean_gain":x.mean(),
            "ci_lower":
                np.quantile(means,0.025),
            "ci_upper":
                np.quantile(means,0.975),
            "win_rate":
                np.mean(x>EPS),
            "tie_rate":
                np.mean(abs(x)<=EPS),
            "loss_rate":
                np.mean(x< -EPS)
        })

boot = pd.DataFrame(
    bootstrap
)

boot.to_csv(
    OUT/"paired_bootstrap.csv",
    index=False
)

# Figure 1: Mean decision loss.

g = comparison[
    comparison["budget"]==2
]

ax = g.set_index(
    "regime"
)[POLICIES].plot(
    kind="bar",
    figsize=(13,6)
)

ax.set_ylabel(
    "Mean total loss per time step"
)

ax.set_xlabel("Environment")
ax.legend(fontsize=8)

plt.xticks(
    rotation=15,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    OUT/"policy_comparison.png",
    dpi=600
)

plt.close()

# Figure 2: Cost decomposition.

g = summary[
    (summary["budget"]==2)
    &
    (
        summary["regime"]
        =="correlated_high"
    )
].set_index("policy")

ax = g[
    [
        "stale_loss",
        "verification_cost",
        "repair_cost"
    ]
].plot(
    kind="bar",
    stacked=True,
    figsize=(12,6)
)

ax.set_ylabel(
    "Cumulative trajectory loss"
)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    OUT/"cost_decomposition.png",
    dpi=600
)

plt.close()

# Figure 3: Abrupt drift.

g = temporal[
    (temporal["budget"]==2)
    &
    (temporal["regime"]=="abrupt")
]

g = g.groupby(
    ["policy","block"]
)["total_loss"].mean().reset_index()

fig,ax = plt.subplots(
    figsize=(11,6)
)

for policy,group in g.groupby(
    "policy"
):

    ax.plot(
        group["block"]*20+9.5,
        group["total_loss"],
        label=policy
    )

ax.axvline(
    T//2,
    linestyle="--",
    label="Drift onset"
)

ax.set_xlabel("Time step")
ax.set_ylabel("Mean decision loss")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT/"abrupt_drift_loss.png",
    dpi=600
)

plt.close(fig)

# Figure 4: Verification efficiency.

g = summary[
    summary["budget"]==2
]

fig,ax = plt.subplots(
    figsize=(10,6)
)

for policy,group in g.groupby(
    "policy"
):

    ax.scatter(
        group["checks"]/T,
        group["loss_per_step"],
        label=policy
    )

ax.set_xlabel(
    "Mean checks per time step"
)

ax.set_ylabel(
    "Mean total loss per time step"
)

ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT/"verification_efficiency.png",
    dpi=600
)

plt.close(fig)

# Analytical and implementation tests.

matrix = transition_matrix(
    *hazard_components(0.04,0.85)
)

test_belief = np.zeros(
    (G,S)
)

test_belief[:,0] = 0.8
test_belief[:,FULL] = 0.2

post0,prob0 = observe(
    test_belief,0,0
)

post1,prob1 = observe(
    test_belief,0,1
)

# Bayesian posterior expectation
# must reproduce the prior.

posterior_identity = (
    prob0*post0
    +prob1*post1
)

test_repair = np.zeros(
    N,dtype=bool
)

test_repair[0] = True

repaired = reset_belief(
    test_belief,
    test_repair
)

scenario_a = make_scenario(
    "correlated_high",0
)

scenario_b = make_scenario(
    "correlated_high",0
)

# No-verification results must not
# depend on the available budget.

no_check = df[
    df["policy"]
    =="no_verification"
].pivot(
    index=[
        "regime",
        "replication"
    ],
    columns="budget",
    values="total_loss"
)

tests = {
    "complete_design":
        bool(len(df)==2400),

    "complete_paired_design":
        bool(len(paired)==300),

    "complete_temporal_design":
        bool(len(temporal)==24000),

    "unique_policy_records":
        bool(not df.duplicated([
            "regime",
            "replication",
            "budget",
            "policy"
        ]).any()),

    "finite_results":
        bool(np.isfinite(
            df.select_dtypes(
                include=[np.number]
            ).to_numpy()
        ).all()),

    "loss_decomposition":
        bool(np.allclose(
            df["total_loss"],
            df["stale_loss"]
            +df["verification_cost"]
            +df["repair_cost"]
        )),

    "nonnegative_costs":
        bool(
            (df[
                [
                    "stale_loss",
                    "verification_cost",
                    "repair_cost"
                ]
            ]>=0).all().all()
        ),

    "valid_verification_budget":
        bool(df["valid_budget"].all()),

    "aggregate_budget_limit":
        bool(
            (
                df["checks"]
                <=df["budget"]*T
            ).all()
        ),

    "unique_verification_targets":
        bool(df["unique_checks"].all()),

    "correct_repair_transition":
        bool(df["valid_repairs"].all()),

    "correct_environment_transition":
        bool(
            df["valid_state_transition"]
            .all()
        ),

    "normalised_posteriors":
        bool(
            df["max_mass_error"].max()
            <1e-9
        ),

    "valid_brier_scores":
        bool(
            df["mean_brier"]
            .between(0,1).all()
        ),

    "valid_stale_reuse_count":
        bool(
            df["stale_reuses"]
            .between(0,T*TASK_SIZE)
            .all()
        ),

    "valid_unnecessary_repairs":
        bool(
            (
                df["unnecessary_repairs"]
                <=df["repairs"]
            ).all()
        ),

    "no_verification_zero_cost":
        bool(
            (
                df.loc[
                    df["policy"]
                    =="no_verification",
                    "verification_cost"
                ]==0
            ).all()
        ),

    "no_verification_budget_invariance":
        bool(np.allclose(
            no_check[1],
            no_check[2]
        )),

    "transition_normalisation":
        bool(np.allclose(
            matrix.sum(axis=1),
            1
        )),

    "matched_marginal_hazard":
        bool(np.allclose(
            matrix[0]@STATES,
            0.04
        )),

    "bayesian_posterior_identity":
        bool(np.allclose(
            posterior_identity,
            test_belief
        )),

    "repair_preserves_other_marginals":
        bool(
            np.isclose(
                marginals(repaired)[0],
                0
            )
            and np.allclose(
                marginals(repaired)[1:],
                marginals(test_belief)[1:]
            )
        ),

    "deterministic_scenario_generation":
        bool(
            all(
                np.array_equal(
                    scenario_a[k],
                    scenario_b[k]
                )
                for k in scenario_a
            )
        )
}

report = {
    "experiment":"V-E02.3A",
    "seed":SEED,
    "memory_items":N,
    "dependency_groups":G,
    "time_steps":T,
    "replications_per_regime":REPS,
    "regimes":REGIMES,
    "budgets":BUDGETS,
    "policies":POLICIES,
    "policy_evaluations":len(df),
    "paired_conditions":len(paired),
    "policy_time_steps":len(df)*T,
    "max_probability_mass_error":
        float(
            df["max_mass_error"].max()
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
print("VAMP VS INDEPENDENT VOI")

print(
    boot[
        boot["contrast"]
        =="VAMP_vs_independent"
    ].round(6).to_string(index=False)
)

print("-"*70)
print("VERIFICATION AND REPAIR SUMMARY")

print(
    summary[
        summary["budget"]==2
    ][
        [
            "regime",
            "policy",
            "checks",
            "repairs",
            "stale_reuses",
            "off_task_checks"
        ]
    ].round(4).to_string(index=False)
)

print("-"*70)
print("VALIDATION")

for name,passed in tests.items():

    print(
        f"{name:45s} "
        f"{'PASS' if passed else 'FAIL'}"
    )

print("-"*70)
print(json.dumps(report,indent=2))

print("Outputs:",OUT.resolve())

if not all(tests.values()):

    raise SystemExit(
        "E02.3A VALIDATION FAILED"
    )

print("E02.3A: ALL VALIDATION TESTS PASSED")
