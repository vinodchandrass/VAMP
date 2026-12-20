import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Reuse validated E02.3A definitions
# without executing its experiment.

source = Path(
    "V1/scripts/E02_3A_closed_loop.py"
).read_text(encoding="utf-8-sig")

marker = 'print("="*70)'

assert marker in source

definitions = source.split(
    marker, 1
)[0]

exec(
    compile(
        definitions,
        "E02_3A_definitions",
        "exec"
    ),
    globals()
)

OUT = Path("V1/results/E02_3B")
OUT.mkdir(parents=True, exist_ok=True)

ALPHAS = np.array([
    0.0, 0.25, 0.50, 0.75, 1.0
])

FORGETTING = 0.005
EWMA_RATE = 0.05
H0 = 0.01804

NEW_POLICIES = [
    "Independent_G",
    "Independent_L2",
    "VAMP_BMA_G",
    "VAMP_BMA_L2",
    "VAMP_AD_G",
    "VAMP_AD_L2",
    "Informed_G",
    "Informed_L2"
]

# Precompute transition structure.

def model_matrices(h, alphas):

    shared = h*alphas

    local = (
        (h-shared)/(1-shared)
    )

    matrices = (
        (1-shared[:,None,None])
        *np.power(
            local[:,None,None],
            NEW_INVALID[None,:,:]
        )
        *np.power(
            1-local[:,None,None],
            REMAIN_VALID[None,:,:]
        )
        *ALLOWED[None,:,:]
    )

    matrices[:,:,FULL] += (
        shared[:,None]
    )

    return matrices

def mixture_marginals(d,w):

    m = d@STATES

    return np.einsum(
        "h,hgk->gk",w,m
    ).reshape(N)

def mixture_risk(d,w,task,L,R):

    p = mixture_marginals(d,w)

    return float(
        np.minimum(
            p[task]*L[task],
            R[task]
        ).sum()
    )

def posterior(d,w,item,y):

    group = item//K
    local = item%K

    unnormalised = (
        d[:,group,:]
        *LIKELIHOOD[local,y]
    )

    evidence = (
        unnormalised.sum(axis=1)
    )

    if np.any(evidence <= 0):

        raise RuntimeError(
            "Zero model evidence"
        )

    mixture_evidence = float(
        w@evidence
    )

    updated_d = d.copy()

    updated_d[:,group,:] = (
        unnormalised
        /evidence[:,None]
    )

    updated_w = (
        w*evidence
        /mixture_evidence
    )

    return (
        updated_d,
        updated_w,
        mixture_evidence
    )

def all_one_step(
    d,w,task,L,R,C,available
):

    # Vectorised expected risks for
    # all available verification targets.

    current = mixture_risk(
        d,w,task,L,R
    )

    m = d@STATES

    values = np.full(
        N,-np.inf
    )

    for group in range(G):

        candidates = np.array([
            i for i in available
            if i//K==group
        ],dtype=int)

        if len(candidates)==0:
            continue

        local = candidates%K

        likelihood = LIKELIHOOD[
            local
        ]

        # Shape: candidate, outcome,
        # hypothesis, joint state.

        unnormalised = (
            likelihood[:,:,None,:]
            *d[None,None,:,group,:]
        )

        evidence = (
            unnormalised.sum(axis=-1)
        )

        outcome_probability = (
            evidence@w
        )

        weighted_evidence = (
            evidence*w[None,None,:]
        )

        # Unnormalised marginal risks
        # after each possible outcome.

        joint_marginal = np.einsum(
            "cyhs,sk,h->cyk",
            unnormalised,
            STATES,
            w
        )

        expected_risk = np.zeros(
            len(candidates)
        )

        for item in task:

            item_group = item//K
            item_local = item%K

            if item_group==group:

                numerator = (
                    joint_marginal[
                        :,:,item_local
                    ]
                )

            else:

                numerator = (
                    weighted_evidence
                    @m[
                        :,item_group,
                        item_local
                    ]
                )

            # Multiplying posterior risk
            # by outcome probability
            # avoids unstable division.

            expected_risk += (
                np.minimum(
                    numerator*L[item],
                    outcome_probability
                    *R[item]
                ).sum(axis=1)
            )

        values[candidates] = (
            current
            -expected_risk
            -C[candidates]
        )

    return values

def choose(
    d,w,task,L,R,C,
    available,depth
):

    if depth<=0 or not available:

        return None,0.0

    values = all_one_step(
        d,w,task,L,R,C,available
    )

    if depth==1:

        best = int(np.argmax(values))

        if values[best]<=EPS:
            return None,0.0

        return best,float(values[best])

    # Exact depth-two planning over
    # the available candidate set.

    current = mixture_risk(
        d,w,task,L,R
    )

    best_item = None
    best_gain = 0.0

    for item in available:

        expected_future = 0.0

        remaining = [
            j for j in available
            if j!=item
        ]

        for y in [0,1]:

            pd_,pw,prob = posterior(
                d,w,item,y
            )

            branch_risk = (
                mixture_risk(
                    pd_,pw,task,L,R
                )
            )

            if remaining:

                second_values = (
                    all_one_step(
                        pd_,pw,
                        task,L,R,C,
                        remaining
                    )
                )

                second_gain = max(
                    0.0,
                    float(
                        np.max(second_values)
                    )
                )

            else:

                second_gain = 0.0

            expected_future += prob*(
                branch_risk-second_gain
            )

        gain = (
            current
            -C[item]
            -expected_future
        )

        if gain>best_gain+EPS:

            best_gain = gain
            best_item = item

    return best_item,best_gain

def update_hazard_stats(
    previous,y,h
):

    l1 = SE if y==1 else 1-SE
    l0 = 1-SP if y==1 else SP

    predicted = (
        previous
        +(1-previous)*h
    )

    evidence = (
        predicted*l1
        +(1-predicted)*l0
    )

    numerator = (
        (1-previous)*h*l1
        /max(evidence,EPS)
    )

    denominator = (
        (1-previous)
        *(h*l1+(1-h)*l0)
        /max(evidence,EPS)
    )

    return numerator,denominator

def reset_models(d,repair):

    result = d.copy()

    for group in range(G):

        sl = slice(
            group*K,(group+1)*K
        )

        mask = int(np.sum(
            repair[sl].astype(int)
            *BITS
        ))

        if mask:

            for j in range(len(d)):

                result[j,group] = (
                    np.bincount(
                        RESET_MAPS[mask],
                        weights=d[j,group],
                        minlength=S
                    )
                )

    return result

def run_policy(
    policy,budget,scenario
):

    informed = policy.startswith(
        "Informed"
    )

    independent = policy.startswith(
        "Independent"
    )

    adaptive = policy.startswith(
        "VAMP_AD"
    )

    lookahead = policy.endswith(
        "_L2"
    )

    alphas = (
        np.array([0.0])
        if informed or independent
        else ALPHAS
    )

    H = len(alphas)

    d = np.zeros((H,G,S))
    d[:,:,0] = 1.0

    w = np.full(H,1/H)

    # Auxiliary independent filter
    # provides a common hazard
    # estimation mechanism.

    auxiliary = np.zeros(N)

    state = np.zeros(
        N,dtype=bool
    )

    h = H0
    ew_num = 20*H0
    ew_den = 20.0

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
        "invalidity_sum":0.0,
        "brier_sum":0.0
    }

    trace = []

    max_mass_error = 0.0

    budget_ok = True
    repair_ok = True
    unique_ok = True
    transition_ok = True
    probability_ok = True

    planning_seconds = 0.0

    for t in range(T):

        before = state.copy()

        state |= scenario[
            "drift_events"
        ][t]

        transition_ok &= bool(
            np.array_equal(
                state,
                before
                |scenario["drift_events"][t]
            )
        )

        if informed:

            true_h,true_g = (
                scenario["hazards"][t]
            )

            matrices = transition_matrix(
                true_h,true_g
            )[None,:,:]

        else:

            matrices = model_matrices(
                h,alphas
            )

        d = np.einsum(
            "hgs,hsk->hgk",
            d,matrices
        )

        if adaptive:

            w = (
                (1-FORGETTING)*w
                +FORGETTING/H
            )

        previous_auxiliary = (
            auxiliary.copy()
        )

        auxiliary += (
            (1-auxiliary)*h
        )

        task = scenario["tasks"][t]
        L = scenario["stale_loss"][t]

        available = list(range(N))
        checked = []

        step_verify = 0.0
        step_off_task = 0

        hazard_num = 0.0
        hazard_den = 0.0

        for step in range(budget):

            depth = (
                min(2,budget-step)
                if lookahead else 1
            )

            plan_start = (
                time.perf_counter()
            )

            item,gain = choose(
                d,w,task,L,R,C,
                available,depth
            )

            planning_seconds += (
                time.perf_counter()
                -plan_start
            )

            if item is None:
                break

            if item in checked:

                unique_ok = False

                raise RuntimeError(
                    "Repeated target"
                )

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

            d,w,_ = posterior(
                d,w,item,y
            )

            if not informed:

                num,den = (
                    update_hazard_stats(
                        previous_auxiliary[item],
                        y,h
                    )
                )

                hazard_num += num
                hazard_den += den

                l1 = SE if y==1 else 1-SE
                l0 = 1-SP if y==1 else SP

                p = auxiliary[item]

                auxiliary[item] = (
                    p*l1
                    /max(
                        p*l1+(1-p)*l0,
                        EPS
                    )
                )

            step_verify += C[item]

            step_off_task += int(
                item not in task
            )

        budget_ok &= bool(
            len(checked)<=budget
        )

        p = mixture_marginals(
            d,w
        )

        probability_ok &= bool(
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

        stale_reuse = (
            reuse&state
        )

        unnecessary = (
            repair&(~state)
        )

        step_stale = float(
            L[stale_reuse].sum()
        )

        step_repair = float(
            R[repair].sum()
        )

        brier = float(
            np.mean(
                (p-state.astype(float))**2
            )
        )

        totals["stale_loss"] += (
            step_stale
        )

        totals["verification_cost"] += (
            step_verify
        )

        totals["repair_cost"] += (
            step_repair
        )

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

        totals["off_task_checks"] += (
            step_off_task
        )

        totals["invalidity_sum"] += (
            state.mean()
        )

        totals["brier_sum"] += brier

        trace.append({
            "time":t,
            "total_loss":
                step_stale
                +step_verify
                +step_repair,
            "stale_loss":step_stale,
            "verification_cost":step_verify,
            "repair_cost":step_repair,
            "checks":len(checked),
            "repairs":int(repair.sum()),
            "stale_reuses":
                int(stale_reuse.sum()),
            "brier":brier,
            "estimated_hazard":
                float(
                    1-(1-true_h)*(1-true_g)
                    if informed else h
                ),
            "estimated_alpha":
                float(
                    true_g/max(
                        1-(1-true_h)*(1-true_g),
                        EPS
                    )
                    if informed
                    else w@alphas
                )
        })

        before_repair = state.copy()

        state[repair] = False

        auxiliary[repair] = 0.0

        d = reset_models(
            d,repair
        )

        repair_ok &= bool(
            np.array_equal(
                state,
                before_repair&(~repair)
            )
            and np.allclose(
                mixture_marginals(
                    d,w
                )[repair],
                0
            )
        )

        if not informed and checked:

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
                d.sum(axis=2)-1
            ))),
            abs(w.sum()-1)
        )

    total_loss = (
        totals["stale_loss"]
        +totals["verification_cost"]
        +totals["repair_cost"]
    )

    return {
        **totals,
        "total_loss":total_loss,
        "loss_per_step":total_loss/T,
        "mean_invalidity":
            totals["invalidity_sum"]/T,
        "mean_brier":
            totals["brier_sum"]/T,
        "planning_seconds":
            planning_seconds,
        "max_mass_error":
            max_mass_error,
        "valid_budget":budget_ok,
        "valid_repairs":repair_ok,
        "unique_checks":unique_ok,
        "valid_state_transition":
            transition_ok,
        "valid_probabilities":
            probability_ok
    },trace

# ------------------------------------------------
# Pre-execution analytical checks
# ------------------------------------------------

print("="*70)
print("VAMP V1 - E02.3B ADAPTIVE LOOKAHEAD")
print("="*70)

rng_test = np.random.default_rng(
    SEED+99
)

test_errors = []
lookahead_violations = 0
posterior_errors = []

for _ in range(50):

    td = rng_test.dirichlet(
        np.ones(S),
        size=(5,G)
    )

    tw = rng_test.dirichlet(
        np.ones(5)
    )

    task = rng_test.choice(
        N,3,replace=False
    )

    L = rng_test.uniform(
        30,150,N
    )

    R = rng_test.uniform(
        5,35,N
    )

    C = rng_test.uniform(
        1,8,N
    )

    available = list(range(N))

    vector_values = all_one_step(
        td,tw,task,L,R,C,available
    )

    current = mixture_risk(
        td,tw,task,L,R
    )

    for i in available:

        expected = 0.0
        expected_p = np.zeros(N)

        for y in [0,1]:

            pd_,pw,prob = posterior(
                td,tw,i,y
            )

            expected += (
                prob*mixture_risk(
                    pd_,pw,task,L,R
                )
            )

            expected_p += (
                prob*mixture_marginals(
                    pd_,pw
                )
            )

        scalar_value = (
            current-expected-C[i]
        )

        test_errors.append(
            abs(
                scalar_value
                -vector_values[i]
            )
        )

        posterior_errors.append(
            float(np.max(np.abs(
                expected_p
                -mixture_marginals(td,tw)
            )))
        )

    _,gain1 = choose(
        td,tw,task,L,R,C,
        available,1
    )

    _,gain2 = choose(
        td,tw,task,L,R,C,
        available,2
    )

    lookahead_violations += int(
        gain2+1e-9<gain1
    )

assert max(test_errors)<1e-9
assert max(posterior_errors)<1e-9
assert lookahead_violations==0

print(
    "Pre-execution analytical checks: PASS"
)

# ------------------------------------------------
# Main experiment
# ------------------------------------------------

start = time.perf_counter()

rows = []
temporal_rows = []

for regime in REGIMES:

    for rep in range(REPS):

        scenario = make_scenario(
            regime,rep
        )

        for budget in BUDGETS:

            for policy in NEW_POLICIES:

                result,trace = run_policy(
                    policy,budget,scenario
                )

                rows.append({
                    "regime":regime,
                    "replication":rep,
                    "budget":budget,
                    "policy":policy,
                    **result
                })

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
                        "policy":policy,
                        **record
                    })

        if (rep+1)%5==0:

            print(
                f"{regime:20s} "
                f"{rep+1}/{REPS} "
                f"elapsed="
                f"{time.perf_counter()-start:.1f}s",
                flush=True
            )

    # Save checkpoints after each regime.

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

# Combine with existing matched pilot.

old = pd.read_csv(
    "V1/results/E02_3A/trial_results.csv"
)

combined = pd.concat(
    [old,df],
    ignore_index=True
)

combined.to_csv(
    OUT/"combined_policy_results.csv",
    index=False
)

summary = combined.groupby(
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

paired = combined.pivot(
    index=[
        "regime",
        "replication",
        "budget"
    ],
    columns="policy",
    values="loss_per_step"
).reset_index()

CONTRASTS = {
    "BMA_G_vs_Independent_G":
        ("Independent_G","VAMP_BMA_G"),

    "BMA_L2_vs_Independent_L2":
        ("Independent_L2","VAMP_BMA_L2"),

    "AD_G_vs_Independent_G":
        ("Independent_G","VAMP_AD_G"),

    "AD_L2_vs_Independent_L2":
        ("Independent_L2","VAMP_AD_L2"),

    "BMA_lookahead_gain":
        ("VAMP_BMA_G","VAMP_BMA_L2"),

    "AD_lookahead_gain":
        ("VAMP_AD_G","VAMP_AD_L2"),

    "Independent_lookahead_gain":
        ("Independent_G","Independent_L2"),

    "AD_vs_BMA":
        ("VAMP_BMA_L2","VAMP_AD_L2"),

    "BMA_vs_fixed_VAMP":
        ("VAMP_D_greedy","VAMP_BMA_L2"),

    "AD_vs_fixed_VAMP":
        ("VAMP_D_greedy","VAMP_AD_L2"),

    "BMA_vs_expected_loss":
        ("expected_loss","VAMP_BMA_L2"),

    "AD_vs_expected_loss":
        ("expected_loss","VAMP_AD_L2")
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
    SEED+1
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

        means = x[idx].mean(
            axis=1
        )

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

boot = pd.DataFrame(
    bootstrap
)

boot.to_csv(
    OUT/"paired_bootstrap.csv",
    index=False
)

runtime = df.groupby(
    ["regime","budget","policy"]
)["planning_seconds"].agg(
    ["mean","std","median"]
).reset_index()

runtime.to_csv(
    OUT/"planning_runtime.csv",
    index=False
)

# ------------------------------------------------
# Figures
# ------------------------------------------------

plot_methods = [
    "expected_loss",
    "independent_VOI",
    "VAMP_D_greedy",
    "Independent_L2",
    "VAMP_BMA_L2",
    "VAMP_AD_L2",
    "Informed_L2"
]

g = comparison[
    comparison["budget"]==2
]

ax = g.set_index(
    "regime"
)[plot_methods].plot(
    kind="bar",
    figsize=(13,6)
)

ax.set_ylabel(
    "Mean total loss per time step"
)

ax.set_xlabel("Environment")
ax.legend(fontsize=8)

plt.xticks(rotation=15,ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"adaptive_policy_comparison.png",
    dpi=600
)

plt.close()

g = temporal[
    (temporal["budget"]==2)
    &
    (temporal["regime"]=="abrupt")
]

g = g.groupby(
    ["policy","block"]
)["estimated_hazard"].mean().reset_index()

fig,ax = plt.subplots(
    figsize=(10,6)
)

for policy,group in g.groupby(
    "policy"
):

    ax.plot(
        group["block"]*20+9.5,
        group["estimated_hazard"],
        label=policy
    )

ax.axvline(
    T//2,
    linestyle="--"
)

ax.set_xlabel("Time step")
ax.set_ylabel("Estimated marginal hazard")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT/"online_hazard_adaptation.png",
    dpi=600
)

plt.close(fig)

g = temporal[
    (temporal["budget"]==2)
    &
    temporal["policy"].isin([
        "VAMP_BMA_L2",
        "VAMP_AD_L2"
    ])
]

g = g.groupby(
    ["regime","policy","block"]
)["estimated_alpha"].mean().reset_index()

fig,ax = plt.subplots(
    figsize=(11,6)
)

for (regime,policy),group in (
    g.groupby(["regime","policy"])
):

    ax.plot(
        group["block"]*20+9.5,
        group["estimated_alpha"],
        label=f"{regime}: {policy}"
    )

ax.set_xlabel("Time step")
ax.set_ylabel("Estimated shared-hazard fraction")
ax.set_ylim(0,1)
ax.legend(fontsize=7)
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT/"online_dependency_adaptation.png",
    dpi=600
)

plt.close(fig)

g = boot[
    (boot["budget"]==2)
    &
    (
        boot["contrast"]
        =="BMA_lookahead_gain"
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
    OUT/"lookahead_paired_gain.png",
    dpi=600
)

plt.close(fig)

# ------------------------------------------------
# Final validation
# ------------------------------------------------

b1 = paired[
    paired["budget"]==1
]

invariance_errors = []

for prefix in [
    "Independent",
    "VAMP_BMA",
    "VAMP_AD",
    "Informed"
]:

    invariance_errors.append(
        float(np.max(np.abs(
            b1[prefix+"_G"]
            -b1[prefix+"_L2"]
        )))
    )

# Reproduce the previous informed
# greedy policy under identical
# scenarios and verification budgets.

informed_error = float(
    np.max(np.abs(
        paired["Informed_G"]
        -paired["informed_VOI"]
    ))
)

matrices = model_matrices(
    0.04,ALPHAS
)

tests = {
    "complete_new_design":
        bool(len(df)==2400),

    "complete_combined_design":
        bool(len(combined)==4800),

    "complete_paired_design":
        bool(len(paired)==300),

    "complete_temporal_design":
        bool(len(temporal)==24000),

    "complete_bootstrap_design":
        bool(len(boot)==120),

    "unique_policy_records":
        bool(not combined.duplicated([
            "regime",
            "replication",
            "budget",
            "policy"
        ]).any()),

    "finite_primary_metrics":
        bool(np.isfinite(
            df.select_dtypes(
                include=[np.number]
            ).to_numpy()
        ).all()),

    "valid_budget":
        bool(df["valid_budget"].all()),

    "aggregate_budget_limit":
        bool((
            df["checks"]
            <=df["budget"]*T
        ).all()),

    "unique_checks":
        bool(df["unique_checks"].all()),

    "correct_repairs":
        bool(df["valid_repairs"].all()),

    "correct_state_transitions":
        bool(
            df["valid_state_transition"]
            .all()
        ),

    "valid_probabilities":
        bool(
            df["valid_probabilities"]
            .all()
        ),

    "normalised_joint_beliefs":
        bool(
            df["max_mass_error"].max()
            <1e-9
        ),

    "loss_decomposition":
        bool(np.allclose(
            df["total_loss"],
            df["stale_loss"]
            +df["verification_cost"]
            +df["repair_cost"]
        )),

    "valid_brier":
        bool(
            df["mean_brier"]
            .between(0,1).all()
        ),

    "normalised_transition_matrices":
        bool(np.allclose(
            matrices.sum(axis=2),1
        )),

    "matched_marginal_hazards":
        bool(np.allclose(
            matrices[:,0,:]@STATES,
            0.04
        )),

    "vectorised_VOI_equivalence":
        bool(max(test_errors)<1e-9),

    "mixture_posterior_identity":
        bool(max(posterior_errors)<1e-9),

    "lookahead_expected_value_dominance":
        bool(lookahead_violations==0),

    "budget_one_planner_equivalence":
        bool(max(invariance_errors)<1e-8),

    "informed_policy_reproduction":
        bool(informed_error<1e-7)
}

report = {
    "experiment":"V-E02.3B",
    "seed":SEED,
    "new_policy_evaluations":len(df),
    "combined_policy_evaluations":
        len(combined),
    "paired_conditions":len(paired),
    "new_policy_time_steps":len(df)*T,
    "dependency_hypotheses":
        ALPHAS.tolist(),
    "forgetting_parameter":
        FORGETTING,
    "max_vectorised_VOI_error":
        max(test_errors),
    "max_posterior_identity_error":
        max(posterior_errors),
    "max_budget_one_difference":
        max(invariance_errors),
    "informed_reproduction_error":
        informed_error,
    "max_probability_mass_error":
        float(df["max_mass_error"].max()),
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
print("ADAPTIVE POLICY LOSS COMPARISON")

print(
    comparison[
        ["regime","budget"]
        +NEW_POLICIES
    ].round(6).to_string(index=False)
)

print("-"*70)
print("MATCHED BASELINE COMPARISON")

print(
    comparison[
        ["regime","budget"]
        +plot_methods
    ].round(6).to_string(index=False)
)

print("-"*70)
print("PRIMARY PAIRED CONTRASTS")

print(
    boot[
        (boot["budget"]==2)
        &
        boot["contrast"].isin([
            "BMA_L2_vs_Independent_L2",
            "AD_L2_vs_Independent_L2",
            "BMA_lookahead_gain",
            "AD_vs_BMA",
            "BMA_vs_fixed_VAMP",
            "BMA_vs_expected_loss"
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
        "E02.3B VALIDATION FAILED"
    )

print("E02.3B: ALL VALIDATION TESTS PASSED")
