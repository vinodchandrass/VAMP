import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.special import xlogy
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

OUT = Path("V1/results/E02_2")
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = Path(
    "V1/results/E02_1/"
    "simulator_trajectories.npz"
)

SEED = 20261214
N = 20
T = 500
G = 4
K = 5

BUDGETS = [1, 2, 4]

REGIMES = [
    "stationary",
    "abrupt",
    "gradual",
    "recurring",
    "correlated"
]

METHODS = [
    "TTL",
    "linear_age",
    "static_survival",
    "bayesian_filter",
    "window_adaptive",
    "EWMA",
    "VAMP_D",
    "informed_reference"
]

CALIBRATION = range(20)
EVALUATION = range(20, 100)

SE = 0.90
SP = 0.95
EPS = 1e-9

WINDOW = 40
ALPHA = 0.05

STATES = (
    (
        np.arange(2**K)[:, None]
        >> np.arange(K)
    ) & 1
).astype(int)

FULL = 2**K-1

GROUP_ID = np.repeat(
    np.arange(G), K
)

def load_trajectory(
    archive, regime, replication
):

    prefix = (
        f"{regime}_{replication:03d}_"
    )

    return {
        key: archive[prefix+key]
        for key in [
            "states",
            "observations",
            "refreshes",
            "probabilities"
        ]
    }

def observation_update(p, y):

    l1 = np.where(
        y == 1, SE, 1-SE
    )

    l0 = np.where(
        y == 1, 1-SP, SP
    )

    numerator = p*l1

    denominator = (
        numerator+(1-p)*l0
    )

    return numerator / np.maximum(
        denominator, EPS
    )

def expected_transition(
    previous, observation
):

    l1 = np.where(
        observation == 1,
        SE,
        1-SE
    )

    l0 = np.where(
        observation == 1,
        1-SP,
        SP
    )

    return l1, l0

def transition_matrix(h, g):

    h = float(np.clip(
        h, EPS, 0.30
    ))

    g = float(np.clip(
        g, 0.0, 0.30
    ))

    old = STATES[:, None, :]
    new = STATES[None, :, :]

    valid_transition = np.all(
        new >= old, axis=2
    )

    newly_invalid = np.sum(
        (old == 0) & (new == 1),
        axis=2
    )

    remaining_valid = np.sum(
        (old == 0) & (new == 0),
        axis=2
    )

    matrix = (
        (1-g)
        *np.power(h,newly_invalid)
        *np.power(
            1-h,remaining_valid
        )
        *valid_transition
    )

    matrix[:, FULL] += g

    return matrix

def joint_reset(distribution, mask):

    bits = int(np.sum(
        mask.astype(int)
        * (2**np.arange(K))
    ))

    mapping = (
        np.arange(2**K)
        & (FULL ^ bits)
    )

    return np.bincount(
        mapping,
        weights=distribution,
        minlength=2**K
    )

def calibration_parameters(
    archive, budget
):

    # Calibration uses only permitted
    # observations and known refreshes.

    records = []

    for regime_id, regime in enumerate(
        REGIMES
    ):

        for rep in CALIBRATION:

            d = load_trajectory(
                archive, regime, rep
            )

            rng = np.random.default_rng(
                np.random.SeedSequence([
                    SEED, regime_id,
                    rep, budget
                ])
            )

            age = np.zeros(
                N, dtype=int
            )

            for t in range(T):

                age += 1
                age[
                    d["refreshes"][t]
                ] = 1

                selected = rng.choice(
                    N,
                    size=budget,
                    replace=False
                )

                for i in selected:

                    records.append((
                        age[i],
                        d["observations"][t,i]
                    ))

    records = np.asarray(records)

    age = records[:,0]
    y = records[:,1]

    # Estimate a global constant hazard
    # by noisy-observation likelihood.

    grid = np.geomspace(
        0.0005, 0.10, 100
    )

    losses = []

    for h in grid:

        p = 1-(1-h)**age

        q = (
            SE*p
            +(1-SP)*(1-p)
        )

        q = np.clip(
            q, EPS, 1-EPS
        )

        nll = -np.mean(
            xlogy(y,q)
            +xlogy(1-y,1-q)
        )

        losses.append(nll)

    h0 = float(
        grid[np.argmin(losses)]
    )

    ttl = max(
        1,
        int(np.ceil(
            np.log(0.5)
            /np.log(1-h0)
        ))
    )

    return h0, ttl

def adaptive_hazard(
    p_previous, y, h
):

    # Expected newly invalid events,
    # conditional on noisy observations.

    l1, l0 = expected_transition(
        p_previous, y
    )

    predicted = (
        p_previous
        +(1-p_previous)*h
    )

    evidence = (
        predicted*l1
        +(1-predicted)*l0
    )

    evidence = np.maximum(
        evidence, EPS
    )

    expected_new = (
        (1-p_previous)*h*l1
        /evidence
    )

    expected_eligible = (
        (1-p_previous)
        *(h*l1+(1-h)*l0)
        /evidence
    )

    return (
        expected_new.sum(),
        expected_eligible.sum()
    )

def joint_observation_update(
    distribution, selected, y
):

    likelihood = np.ones(
        2**K
    )

    for i, observation in zip(
        selected, y
    ):

        invalid = STATES[:,i] == 1

        if observation == 1:

            likelihood *= np.where(
                invalid, SE, 1-SP
            )

        else:

            likelihood *= np.where(
                invalid, 1-SE, SP
            )

    posterior = (
        distribution*likelihood
    )

    return posterior / max(
        posterior.sum(), EPS
    )

def estimate(
    observations,
    refreshes,
    selected,
    h0,
    ttl,
    known_hazards=None
):

    # No hidden validity state is
    # accepted by this function.

    prediction = np.zeros(
        (len(METHODS), T, N)
    )

    age = np.zeros(
        N, dtype=int
    )

    p_static = np.zeros(N)
    p_window = np.zeros(N)
    p_ewma = np.zeros(N)

    h_window = h0
    h_ewma = h0

    history = []

    ew_num = h0*20
    ew_den = 20.0

    joint = np.zeros(
        (G,2**K)
    )

    reference = np.zeros_like(
        joint
    )

    joint[:,0] = 1.0
    reference[:,0] = 1.0

    # Preliminary shared-hazard
    # assumption, fixed in advance.

    shared_fraction = 0.25

    for t in range(T):

        reset = refreshes[t]
        idx = selected[t]

        y = observations[t,idx]

        age += 1
        age[reset] = 1

        prediction[0,t] = np.where(
            age >= ttl,
            0.95,
            0.05
        )

        prediction[1,t] = np.clip(
            age/(2*ttl),
            0.01,
            0.99
        )

        prediction[2,t] = (
            1-(1-h0)**age
        )

        p_static[reset] = 0
        p_window[reset] = 0
        p_ewma[reset] = 0

        # Store pre-transition beliefs
        # for causal hazard adaptation.

        previous_window = (
            p_window.copy()
        )

        previous_ewma = (
            p_ewma.copy()
        )

        p_static += (
            (1-p_static)*h0
        )

        p_window += (
            (1-p_window)*h_window
        )

        p_ewma += (
            (1-p_ewma)*h_ewma
        )

        # Assimilate current observations.

        p_static[idx] = (
            observation_update(
                p_static[idx], y
            )
        )

        p_window[idx] = (
            observation_update(
                p_window[idx], y
            )
        )

        p_ewma[idx] = (
            observation_update(
                p_ewma[idx], y
            )
        )

        prediction[3,t] = p_static
        prediction[4,t] = p_window
        prediction[5,t] = p_ewma

        # Dependency-aware transition.
        # Preserve the estimated marginal
        # hazard under shared events.

        shared = (
            shared_fraction*h_ewma
        )

        local = (
            (h_ewma-shared)
            /(1-shared)
        )

        matrix = transition_matrix(
            local, shared
        )

        if known_hazards is not None:

            rh, rg = known_hazards[t,:2]

            reference_matrix = (
                transition_matrix(rh,rg)
            )

        for group in range(G):

            sl = slice(
                group*K,
                (group+1)*K
            )

            joint[group] = joint_reset(
                joint[group],
                reset[sl]
            )

            joint[group] = (
                joint[group] @ matrix
            )

            in_group = (
                GROUP_ID[idx] == group
            )

            local_idx = (
                idx[in_group]-group*K
            )

            local_y = y[in_group]

            joint[group] = (
                joint_observation_update(
                    joint[group],
                    local_idx,
                    local_y
                )
            )

            prediction[6,t,sl] = (
                joint[group] @ STATES
            )

            if known_hazards is not None:

                reference[group] = (
                    joint_reset(
                        reference[group],
                        reset[sl]
                    )
                )

                reference[group] = (
                    reference[group]
                    @reference_matrix
                )

                reference[group] = (
                    joint_observation_update(
                        reference[group],
                        local_idx,
                        local_y
                    )
                )

                prediction[7,t,sl] = (
                    reference[group]
                    @STATES
                )

        # Adapt hazards for the NEXT
        # time step, never retrospectively.

        num, den = adaptive_hazard(
            previous_window[idx],
            y,
            h_window
        )

        history.append((num,den))

        if len(history) > WINDOW:

            history.pop(0)

        hist = np.asarray(history)

        h_window = float(np.clip(
            (
                hist[:,0].sum()+20*h0
            ) / (
                hist[:,1].sum()+20
            ),
            0.0001,
            0.20
        ))

        num, den = adaptive_hazard(
            previous_ewma[idx],
            y,
            h_ewma
        )

        ew_num = (
            (1-ALPHA)*ew_num
            +ALPHA*num
        )

        ew_den = (
            (1-ALPHA)*ew_den
            +ALPHA*den
        )

        h_ewma = float(np.clip(
            ew_num/max(ew_den,EPS),
            0.0001,
            0.20
        ))

    return prediction

def metrics(p, z):

    p = np.clip(
        p.ravel(), EPS, 1-EPS
    )

    z = z.ravel()

    brier = np.mean(
        (p-z)**2
    )

    nll = -np.mean(
        xlogy(z,p)
        +xlogy(1-z,1-p)
    )

    bins = np.minimum(
        (p*10).astype(int),9
    )

    ece = 0.0

    for b in range(10):

        mask = bins == b

        if mask.any():

            ece += (
                mask.mean()
                *abs(
                    p[mask].mean()
                    -z[mask].mean()
                )
            )

    detected = p >= 0.5

    tp = np.sum(
        detected & (z==1)
    )

    fn = np.sum(
        (~detected) & (z==1)
    )

    fp = np.sum(
        detected & (z==0)
    )

    tn = np.sum(
        (~detected) & (z==0)
    )

    return {
        "brier": float(brier),
        "nll": float(nll),
        "ece": float(ece),
        "auroc": float(
            roc_auc_score(z,p)
        ),
        "auprc": float(
            average_precision_score(z,p)
        ),
        "recall":
            float(tp/max(tp+fn,1)),
        "specificity":
            float(tn/max(tn+fp,1))
    }

print("="*70)
print("VAMP V1 - E02.2 TEMPORAL VALIDITY")
print("="*70)

start = time.perf_counter()

archive = np.load(
    SOURCE, allow_pickle=False
)

rows = []
temporal_rows = []
calibration_rows = []

probability_valid = True
budget_valid = True

for budget in BUDGETS:

    h0, ttl = calibration_parameters(
        archive, budget
    )

    calibration_rows.append({
        "budget": budget,
        "estimated_hazard": h0,
        "ttl": ttl
    })

    print(
        f"Budget={budget} "
        f"calibrated hazard={h0:.6f} "
        f"TTL={ttl}"
    )

    for regime_id, regime in enumerate(
        REGIMES
    ):

        for rep in EVALUATION:

            d = load_trajectory(
                archive, regime, rep
            )

            rng = np.random.default_rng(
                np.random.SeedSequence([
                    SEED,
                    regime_id,
                    rep,
                    budget
                ])
            )

            selected = np.array([
                rng.choice(
                    N,
                    size=budget,
                    replace=False
                )
                for _ in range(T)
            ])

            budget_valid &= bool(
                all(
                    len(np.unique(s))
                    == budget
                    for s in selected
                )
            )

            # Mask unobserved entries.
            # Only selected observations
            # are passed to the estimators.

            visible = np.full(
                (T,N), -1,
                dtype=np.int8
            )

            for t in range(T):

                visible[
                    t,selected[t]
                ] = d["observations"][
                    t,selected[t]
                ]

            prediction = estimate(
                visible,
                d["refreshes"],
                selected,
                h0,
                ttl,
                known_hazards=
                    d["probabilities"]
            )

            probability_valid &= bool(
                np.isfinite(
                    prediction
                ).all()
                and
                prediction.min()
                    >= -EPS
                and
                prediction.max()
                    <= 1+EPS
            )

            # Hidden ground truth enters
            # only the evaluation section.

            z = d["states"]

            for m, method in enumerate(
                METHODS
            ):

                p = prediction[m]

                result = metrics(p,z)

                rows.append({
                    "budget": budget,
                    "regime": regime,
                    "replication": rep,
                    "method": method,
                    **result
                })

                # Aggregate temporal
                # errors into 25-step blocks.

                for block in range(20):

                    sl = slice(
                        block*25,
                        (block+1)*25
                    )

                    temporal_rows.append({
                        "budget": budget,
                        "regime": regime,
                        "replication": rep,
                        "method": method,
                        "time_block": block,
                        "brier": float(
                            np.mean(
                                (
                                    p[sl]
                                    -z[sl]
                                )**2
                            )
                        )
                    })

            if (rep-19)%20 == 0:

                print(
                    f"B={budget} "
                    f"{regime:12s} "
                    f"{rep-19}/80"
                )

archive.close()

df = pd.DataFrame(rows)

temporal = pd.DataFrame(
    temporal_rows
)

calibration = pd.DataFrame(
    calibration_rows
)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

temporal.to_csv(
    OUT/"temporal_results.csv",
    index=False
)

calibration.to_csv(
    OUT/"calibration_parameters.csv",
    index=False
)

summary = df.groupby(
    ["budget","regime","method"]
)[
    [
        "brier",
        "nll",
        "ece",
        "auroc",
        "auprc",
        "recall",
        "specificity"
    ]
].mean().reset_index()

summary.to_csv(
    OUT/"method_summary.csv",
    index=False
)

comparison = summary.pivot(
    index=["budget","regime"],
    columns="method",
    values="brier"
).reset_index()

comparison.to_csv(
    OUT/"brier_comparison.csv",
    index=False
)

paired = df.pivot(
    index=[
        "budget",
        "regime",
        "replication"
    ],
    columns="method",
    values="brier"
).reset_index()

paired["VAMP_vs_EWMA"] = (
    paired.EWMA
    -paired.VAMP_D
)

paired["VAMP_vs_static"] = (
    paired.static_survival
    -paired.VAMP_D
)

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

# Paired bootstrap at the independent
# trajectory level.

rng = np.random.default_rng(
    SEED+1
)

bootstrap = []

for (budget,regime), group in (
    paired.groupby(
        ["budget","regime"]
    )
):

    for metric in [
        "VAMP_vs_EWMA",
        "VAMP_vs_static"
    ]:

        x = group[metric].to_numpy()

        indices = rng.integers(
            0,len(x),
            size=(2000,len(x))
        )

        means = x[indices].mean(
            axis=1
        )

        bootstrap.append({
            "budget": budget,
            "regime": regime,
            "contrast": metric,
            "mean_gain": x.mean(),
            "ci_lower":
                np.quantile(means,0.025),
            "ci_upper":
                np.quantile(means,0.975),
            "win_rate":
                np.mean(x>1e-9),
            "loss_rate":
                np.mean(x< -1e-9)
        })

pd.DataFrame(bootstrap).to_csv(
    OUT/"paired_bootstrap.csv",
    index=False
)

# Figure 1: Estimator comparison.

g = comparison[
    comparison["budget"] == 2
]

ax = g.set_index(
    "regime"
)[METHODS].plot(
    kind="bar",
    figsize=(13,6)
)

ax.set_ylabel("Brier score")
ax.set_xlabel("Drift regime")
ax.legend(fontsize=8)

plt.xticks(
    rotation=15,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    OUT/"estimator_comparison.png",
    dpi=600
)

plt.close()

# Figure 2: Verification budget.

g = summary.groupby(
    ["budget","method"]
)["brier"].mean().reset_index()

fig, ax = plt.subplots(
    figsize=(9,6)
)

for method, group in g.groupby(
    "method"
):

    ax.plot(
        group.budget,
        group.brier,
        marker="o",
        label=method
    )

ax.set_xlabel(
    "Verification budget per step"
)

ax.set_ylabel("Mean Brier score")
ax.set_xticks(BUDGETS)
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT/"verification_budget.png",
    dpi=600
)

plt.close(fig)

# Figure 3: Temporal adaptation.

g = temporal[
    (temporal["budget"]==2)
    &
    (temporal["regime"]=="abrupt")
]

g = g.groupby(
    ["method","time_block"]
)["brier"].mean().reset_index()

fig, ax = plt.subplots(
    figsize=(10,6)
)

for method, group in g.groupby(
    "method"
):

    ax.plot(
        group.time_block*25+12,
        group.brier,
        label=method
    )

ax.axvline(
    250,
    linestyle="--",
    label="Drift onset"
)

ax.set_xlabel("Time step")
ax.set_ylabel("Mean Brier score")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT/"abrupt_drift_adaptation.png",
    dpi=600
)

plt.close(fig)

# Validation.

matrix = transition_matrix(
    0.005,0.035
)

tests = {
    "complete_design":
        bool(len(df)==9600),

    "complete_paired_design":
        bool(len(paired)==1200),

    "complete_temporal_design":
        bool(len(temporal)==192000),

    "complete_calibration":
        bool(len(calibration)==3),

    "disjoint_calibration_evaluation":
        bool(
            set(CALIBRATION)
            .isdisjoint(EVALUATION)
        ),

    "unique_records":
        bool(not df.duplicated([
            "budget",
            "regime",
            "replication",
            "method"
        ]).any()),

    "finite_metrics":
        bool(np.isfinite(
            df.select_dtypes(
                include=[np.number]
            ).to_numpy()
        ).all()),

    "valid_probability_predictions":
        bool(probability_valid),

    "valid_verification_budget":
        bool(budget_valid),

    "valid_brier_scores":
        bool(df.brier.between(
            0,1
        ).all()),

    "valid_calibration_errors":
        bool(df.ece.between(
            0,1
        ).all()),

    "valid_auroc":
        bool(df.auroc.between(
            0,1
        ).all()),

    "valid_auprc":
        bool(df.auprc.between(
            0,1
        ).all()),

    "nonnegative_nll":
        bool((df.nll>=0).all()),

    "transition_matrix_normalisation":
        bool(np.allclose(
            matrix.sum(axis=1),
            1.0
        )),

    "absorbing_invalid_state":
        bool(np.isclose(
            matrix[FULL,FULL],
            1.0
        )),

    "transition_marginal_calibration":
        bool(np.allclose(
            matrix[0]@STATES,
            1-(1-0.005)*(1-0.035)
        ))
}

report = {
    "experiment": "V-E02.2",
    "seed": SEED,
    "calibration_trajectories": 100,
    "evaluation_trajectories": 400,
    "budgets": BUDGETS,
    "estimators": METHODS,
    "estimator_evaluations": len(df),
    "memory_predictions": len(df)*T*N,
    "paired_conditions": len(paired),
    "elapsed_seconds":
        time.perf_counter()-start,
    "tests": tests,
    "passed": sum(tests.values()),
    "failed":
        len(tests)-sum(tests.values())
}

(OUT/"summary.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

print("-"*70)
print("CALIBRATION PARAMETERS")

print(
    calibration.round(6)
    .to_string(index=False)
)

print("-"*70)
print("BRIER SCORE COMPARISON")

print(
    comparison.round(6)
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
print(json.dumps(report,indent=2))

print("Outputs:",OUT.resolve())

if not all(tests.values()):

    raise SystemExit(
        "E02.2 VALIDATION FAILED"
    )

print("E02.2: ALL VALIDATION TESTS PASSED")
