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

OUT = Path("V1/results/E02_2B")
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = Path(
    "V1/results/E02_1/"
    "simulator_trajectories.npz"
)

CALIBRATION = Path(
    "V1/results/E02_2/"
    "calibration_parameters.csv"
)

SEED = 20261214
N = 20
T = 500
G = 4
K = 5
S = 2**K

SE = 0.90
SP = 0.95
EPS = 1e-12

FORGETTING = 0.005
EWMA_RATE = 0.05

ALPHAS = np.array([
    0.0, 0.25, 0.50, 0.75, 1.0
])

H = len(ALPHAS)

BUDGETS = [1, 2, 4]

REGIMES = [
    "stationary",
    "abrupt",
    "gradual",
    "recurring",
    "correlated"
]

METHODS = [
    "independent",
    "VAMP_D25",
    "VAMP_D50",
    "VAMP_D75",
    "VAMP_D100",
    "VAMP_BMA",
    "VAMP_AD",
    "informed_reference"
]

STATES = (
    (
        np.arange(S)[:, None]
        >> np.arange(K)
    ) & 1
).astype(float)

FULL = S-1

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

BITS = 2**np.arange(K)

RESET_MAPS = np.array([
    np.arange(S) & (FULL ^ mask)
    for mask in range(S)
])

def transition_matrix(h, g):

    h = float(np.clip(h,0,1))
    g = float(np.clip(g,0,1))

    matrix = (
        (1-g)
        *np.power(h,NEW_INVALID)
        *np.power(1-h,REMAIN_VALID)
        *ALLOWED
    )

    matrix[:,FULL] += g

    return matrix

def hypothesis_matrices(h):

    shared = ALPHAS*h

    local = (
        (h-shared)
        /np.maximum(1-shared,EPS)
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

def reset_distribution(p, mask):

    if mask == 0:
        return p.copy()

    return np.bincount(
        RESET_MAPS[mask],
        weights=p,
        minlength=S
    )

def observation_likelihood(y):

    likelihood = np.ones(S)

    for i in range(K):

        if y[i] == -1:
            continue

        if y[i] == 1:

            likelihood *= np.where(
                STATES[:,i] == 1,
                SE, 1-SP
            )

        else:

            likelihood *= np.where(
                STATES[:,i] == 1,
                1-SE, SP
            )

    return likelihood

def normalise(p):

    total = p.sum()

    if not np.isfinite(total) or total <= 0:
        raise RuntimeError(
            "Invalid probability mass"
        )

    return p/total

def hazard_statistics(previous, y, h):

    l1 = np.where(
        y == 1, SE, 1-SE
    )

    l0 = np.where(
        y == 1, 1-SP, SP
    )

    predicted = (
        previous
        +(1-previous)*h
    )

    evidence = np.maximum(
        predicted*l1
        +(1-predicted)*l0,
        EPS
    )

    numerator = (
        (1-previous)*h*l1
        /evidence
    )

    denominator = (
        (1-previous)
        *(h*l1+(1-h)*l0)
        /evidence
    )

    return (
        numerator.sum(),
        denominator.sum()
    )

def estimate(
    visible,
    refreshes,
    h0,
    reference_hazards
):

    # Ground-truth validity is not
    # an input to this function.

    prediction = np.zeros(
        (len(METHODS),T,N)
    )

    bma_weights = np.full(H,1/H)
    adaptive_weights = np.full(H,1/H)

    weights_history = np.zeros(
        (T,2,H)
    )

    hazard_history = np.zeros(T)

    distributions = np.zeros(
        (H,G,S)
    )

    distributions[:,:,0] = 1.0

    reference = np.zeros(
        (G,S)
    )

    reference[:,0] = 1.0

    h = h0

    ew_num = h0*20
    ew_den = 20.0

    max_mass_error = 0.0

    for t in range(T):

        hazard_history[t] = h

        matrices = hypothesis_matrices(h)

        rh, rg = reference_hazards[t,:2]

        ref_matrix = transition_matrix(
            rh,rg
        )

        previous_independent = np.zeros(N)

        hypothesis_loglik = np.zeros(H)

        marginals = np.zeros(
            (H,N)
        )

        for group in range(G):

            sl = slice(
                group*K,
                (group+1)*K
            )

            mask = int(np.sum(
                refreshes[t,sl]
                .astype(int)*BITS
            ))

            likelihood = (
                observation_likelihood(
                    visible[t,sl]
                )
            )

            if mask:

                for k in range(H):

                    distributions[k,group] = (
                        reset_distribution(
                            distributions[k,group],
                            mask
                        )
                    )

                reference[group] = (
                    reset_distribution(
                        reference[group],
                        mask
                    )
                )

            previous_independent[sl] = (
                distributions[0,group]
                @STATES
            )

            prior = np.einsum(
                "hi,hij->hj",
                distributions[:,group],
                matrices
            )

            unnormalised = (
                prior*likelihood[None,:]
            )

            evidence = (
                unnormalised.sum(axis=1)
            )

            if np.any(evidence <= 0):
                raise RuntimeError(
                    "Zero predictive evidence"
                )

            distributions[:,group] = (
                unnormalised
                /evidence[:,None]
            )

            hypothesis_loglik += (
                np.log(evidence)
            )

            marginals[:,sl] = (
                distributions[:,group]
                @STATES
            )

            reference[group] = normalise(
                (
                    reference[group]
                    @ref_matrix
                )*likelihood
            )

            prediction[7,t,sl] = (
                reference[group]
                @STATES
            )

        # All fixed hypotheses use the
        # same estimated marginal hazard.

        prediction[:5,t] = marginals

        # Numerically stable likelihoods.

        relative_likelihood = np.exp(
            hypothesis_loglik
            -hypothesis_loglik.max()
        )

        bma_weights = normalise(
            bma_weights
            *relative_likelihood
        )

        adaptive_prior = (
            (1-FORGETTING)
            *adaptive_weights
            +FORGETTING/H
        )

        adaptive_weights = normalise(
            adaptive_prior
            *relative_likelihood
        )

        prediction[5,t] = (
            bma_weights@marginals
        )

        prediction[6,t] = (
            adaptive_weights@marginals
        )

        weights_history[t,0] = (
            bma_weights
        )

        weights_history[t,1] = (
            adaptive_weights
        )

        max_mass_error = max(
            max_mass_error,
            float(np.max(np.abs(
                distributions.sum(axis=2)
                -1
            ))),
            float(np.max(np.abs(
                reference.sum(axis=1)
                -1
            ))),
            abs(bma_weights.sum()-1),
            abs(adaptive_weights.sum()-1)
        )

        # Update marginal hazard using
        # only currently observed entries.
        # The new estimate is used at t+1.

        selected = np.flatnonzero(
            visible[t] >= 0
        )

        num, den = hazard_statistics(
            previous_independent[selected],
            visible[t,selected],
            h
        )

        ew_num = (
            (1-EWMA_RATE)*ew_num
            +EWMA_RATE*num
        )

        ew_den = (
            (1-EWMA_RATE)*ew_den
            +EWMA_RATE*den
        )

        h = float(np.clip(
            ew_num/max(ew_den,EPS),
            0.0001,
            0.20
        ))

    return (
        prediction,
        weights_history,
        hazard_history,
        max_mass_error
    )

def metrics(p,z):

    p = np.clip(
        p.ravel(),
        EPS,1-EPS
    )

    z = z.ravel()

    bins = np.minimum(
        (p*10).astype(int),
        9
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

    return {
        "brier":
            float(np.mean((p-z)**2)),
        "nll":
            float(-np.mean(
                xlogy(z,p)
                +xlogy(1-z,1-p)
            )),
        "ece": float(ece),
        "auroc":
            float(roc_auc_score(z,p)),
        "auprc":
            float(average_precision_score(z,p))
    }

print("="*70)
print("VAMP V1 - E02.2B ADAPTIVE DEPENDENCIES")
print("="*70)

start = time.perf_counter()

calibration = pd.read_csv(
    CALIBRATION
).set_index("budget")

archive = np.load(
    SOURCE,
    allow_pickle=False
)

rows = []
weight_rows = []
temporal_rows = []

max_mass_error = 0.0
valid_probabilities = True
valid_observations = True

for budget in BUDGETS:

    h0 = float(
        calibration.loc[
            budget,
            "estimated_hazard"
        ]
    )

    for regime_id, regime in enumerate(
        REGIMES
    ):

        for rep in range(20,100):

            prefix = (
                f"{regime}_{rep:03d}_"
            )

            refreshes = archive[
                prefix+"refreshes"
            ]

            observations = archive[
                prefix+"observations"
            ]

            reference_hazards = archive[
                prefix+"probabilities"
            ]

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

            visible = np.full(
                (T,N),
                -1,
                dtype=np.int8
            )

            for t in range(T):

                visible[t,selected[t]] = (
                    observations[
                        t,selected[t]
                    ]
                )

            valid_observations &= bool(
                np.all(
                    (visible>=0).sum(axis=1)
                    ==budget
                )
            )

            p,w,h,error = estimate(
                visible,
                refreshes,
                h0,
                reference_hazards
            )

            max_mass_error = max(
                max_mass_error,
                error
            )

            valid_probabilities &= bool(
                np.isfinite(p).all()
                and p.min()>=-1e-9
                and p.max()<=1+1e-9
            )

            # Hidden validity is loaded
            # exclusively for evaluation.

            z = archive[
                prefix+"states"
            ]

            for m,method in enumerate(
                METHODS
            ):

                rows.append({
                    "budget": budget,
                    "regime": regime,
                    "replication": rep,
                    "method": method,
                    **metrics(p[m],z)
                })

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
                                (p[m,sl]-z[sl])**2
                            )
                        )
                    })

            for block in range(20):

                sl = slice(
                    block*25,
                    (block+1)*25
                )

                for j,method in enumerate([
                    "VAMP_BMA",
                    "VAMP_AD"
                ]):

                    mean_weights = (
                        w[sl,j].mean(axis=0)
                    )

                    record = {
                        "budget": budget,
                        "regime": regime,
                        "replication": rep,
                        "time_block": block,
                        "method": method,
                        "estimated_alpha":
                            float(
                                mean_weights@ALPHAS
                            ),
                        "estimated_hazard":
                            float(h[sl].mean())
                    }

                    for k,alpha in enumerate(
                        ALPHAS
                    ):

                        record[
                            f"weight_{alpha:.2f}"
                        ] = float(
                            mean_weights[k]
                        )

                    weight_rows.append(
                        record
                    )

            if (rep-19)%20 == 0:

                print(
                    f"B={budget} "
                    f"{regime:12s} "
                    f"{rep-19}/80"
                )

archive.close()

df = pd.DataFrame(rows)
weights = pd.DataFrame(weight_rows)
temporal = pd.DataFrame(temporal_rows)

df.to_csv(
    OUT/"trial_results.csv",
    index=False
)

weights.to_csv(
    OUT/"dependency_weights.csv",
    index=False
)

temporal.to_csv(
    OUT/"temporal_results.csv",
    index=False
)

summary = df.groupby(
    ["budget","regime","method"]
)[
    ["brier","nll","ece","auroc","auprc"]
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

CONTRASTS = {
    "AD_vs_independent":
        "independent",
    "AD_vs_D25":
        "VAMP_D25",
    "AD_vs_BMA":
        "VAMP_BMA"
}

for contrast,baseline in (
    CONTRASTS.items()
):

    paired[contrast] = (
        paired[baseline]
        -paired["VAMP_AD"]
    )

paired.to_csv(
    OUT/"paired_results.csv",
    index=False
)

rng = np.random.default_rng(
    SEED+1
)

bootstrap = []

for (budget,regime),group in (
    paired.groupby(
        ["budget","regime"]
    )
):

    for contrast in CONTRASTS:

        x = group[contrast].to_numpy()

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
            "contrast": contrast,
            "mean_gain": x.mean(),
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

weight_summary = weights.groupby(
    [
        "budget",
        "regime",
        "method",
        "time_block"
    ]
)[
    ["estimated_alpha","estimated_hazard"]
].mean().reset_index()

weight_summary.to_csv(
    OUT/"dependency_weight_summary.csv",
    index=False
)

final_weights = weight_summary[
    weight_summary["time_block"]==19
].pivot(
    index=["budget","regime"],
    columns="method",
    values="estimated_alpha"
).reset_index()

final_weights.to_csv(
    OUT/"final_dependency_estimates.csv",
    index=False
)

# Cross-experiment replication check.
# E02.2 used the same selected observations
# and marginal hazard adaptation.

previous = pd.read_csv(
    "V1/results/E02_2/trial_results.csv"
)

previous = previous[
    previous["method"].isin([
        "EWMA",
        "VAMP_D",
        "informed_reference"
    ])
].copy()

previous["method"] = previous[
    "method"
].replace({
    "EWMA":"independent",
    "VAMP_D":"VAMP_D25"
})

audit = df.merge(
    previous[
        [
            "budget",
            "regime",
            "replication",
            "method",
            "brier"
        ]
    ],
    on=[
        "budget",
        "regime",
        "replication",
        "method"
    ],
    suffixes=("_new","_previous")
)

audit["absolute_difference"] = abs(
    audit["brier_new"]
    -audit["brier_previous"]
)

audit.to_csv(
    OUT/"cross_experiment_audit.csv",
    index=False
)

# Figure 1: Brier score comparison.

plot_methods = [
    "independent",
    "VAMP_D25",
    "VAMP_D75",
    "VAMP_BMA",
    "VAMP_AD",
    "informed_reference"
]

g = comparison[
    comparison["budget"]==2
]

ax = g.set_index(
    "regime"
)[plot_methods].plot(
    kind="bar",
    figsize=(12,6)
)

ax.set_ylabel("Brier score")
ax.set_xlabel("Drift regime")
ax.legend(fontsize=8)

plt.xticks(rotation=15,ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"adaptive_estimator_comparison.png",
    dpi=600
)

plt.close()

# Figure 2: Dependency learning.

g = weight_summary[
    (weight_summary["budget"]==2)
    &
    (weight_summary["method"]=="VAMP_AD")
]

fig,ax = plt.subplots(
    figsize=(10,6)
)

for regime,group in g.groupby(
    "regime"
):

    ax.plot(
        group["time_block"]*25+12,
        group["estimated_alpha"],
        label=regime
    )

ax.set_xlabel("Time step")
ax.set_ylabel("Estimated shared-hazard fraction")
ax.set_ylim(0,1)
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT/"adaptive_dependency_learning.png",
    dpi=600
)

plt.close(fig)

# Figure 3: Verification budgets.

g = summary[
    summary["regime"]=="correlated"
]

fig,ax = plt.subplots(
    figsize=(9,6)
)

for method,group in g.groupby(
    "method"
):

    ax.plot(
        group["budget"],
        group["brier"],
        marker="o",
        label=method
    )

ax.set_xlabel("Verification budget")
ax.set_ylabel("Brier score")
ax.set_xticks(BUDGETS)
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT/"correlated_budget_comparison.png",
    dpi=600
)

plt.close(fig)

# Figure 4: Paired confidence intervals.

g = boot[
    (boot["budget"]==2)
    &
    (boot["contrast"]=="AD_vs_D25")
].reset_index(drop=True)

fig,ax = plt.subplots(
    figsize=(8,5)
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
    "Paired Brier score reduction"
)

fig.tight_layout()

fig.savefig(
    OUT/"paired_adaptive_improvement.png",
    dpi=600
)

plt.close(fig)

# Validation.

matrices = hypothesis_matrices(
    0.04
)

marginals = np.array([
    matrix[0]@STATES
    for matrix in matrices
])

weight_columns = [
    f"weight_{a:.2f}"
    for a in ALPHAS
]

tests = {
    "complete_design":
        bool(len(df)==9600),

    "complete_paired_design":
        bool(len(paired)==1200),

    "complete_temporal_design":
        bool(len(temporal)==192000),

    "complete_weight_design":
        bool(len(weights)==48000),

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
        bool(valid_probabilities),

    "valid_observation_budget":
        bool(valid_observations),

    "valid_brier_scores":
        bool(df["brier"].between(
            0,1
        ).all()),

    "valid_calibration_errors":
        bool(df["ece"].between(
            0,1
        ).all()),

    "valid_dependency_estimates":
        bool(weights[
            "estimated_alpha"
        ].between(
            -1e-9,1+1e-9
        ).all()),

    "normalised_model_weights":
        bool(np.allclose(
            weights[
                weight_columns
            ].sum(axis=1),
            1
        )),

    "normalised_joint_posteriors":
        bool(max_mass_error<1e-9),

    "normalised_transition_matrices":
        bool(np.allclose(
            matrices.sum(axis=2),
            1
        )),

    "matched_marginal_hazards":
        bool(np.allclose(
            marginals,
            0.04
        )),

    "complete_replication_audit":
        bool(len(audit)==3600),

    "cross_experiment_reproduction":
        bool(
            len(audit)==3600
            and audit[
                "absolute_difference"
            ].max()<1e-7
        )
}

report = {
    "experiment":"V-E02.2B",
    "seed":SEED,
    "dependency_hypotheses":
        ALPHAS.tolist(),
    "forgetting_parameter":
        FORGETTING,
    "evaluation_trajectories":400,
    "budgets":BUDGETS,
    "estimator_evaluations":len(df),
    "paired_conditions":len(paired),
    "memory_predictions":len(df)*T*N,
    "max_probability_mass_error":
        max_mass_error,
    "max_replication_difference":
        float(
            audit[
                "absolute_difference"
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
print("BRIER SCORE COMPARISON")

print(
    comparison.round(6)
    .to_string(index=False)
)

print("-"*70)
print("FINAL DEPENDENCY ESTIMATES")

print(
    final_weights.round(6)
    .to_string(index=False)
)

print("-"*70)
print("PAIRED BOOTSTRAP - AD VS D25")

print(
    boot[
        boot["contrast"]=="AD_vs_D25"
    ].round(6).to_string(index=False)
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
        "E02.2B VALIDATION FAILED"
    )

print("E02.2B: ALL VALIDATION TESTS PASSED")
