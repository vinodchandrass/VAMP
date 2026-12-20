import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("V1/results/E02_1")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261213
N = 20
GROUPS = 4
REPLICATIONS = 100
STEPS = 500

REGIMES = [
    "stationary",
    "abrupt",
    "gradual",
    "recurring",
    "correlated"
]

GROUP_ID = np.repeat(
    np.arange(GROUPS),
    N // GROUPS
)

REFRESH_INTERVAL = 50

def environment(regime, t):

    individual = 0.005
    shared = 0.0

    sensitivity = 0.90
    specificity = 0.95

    if regime == "abrupt":

        if t >= 250:
            individual = 0.04

    elif regime == "gradual":

        individual = (
            0.005
            + 0.035*t/(STEPS-1)
        )

    elif regime == "recurring":

        individual = (
            0.005
            if (t//50)%2 == 0
            else 0.04
        )

    elif regime == "correlated":

        individual = 0.005
        shared = 0.035

    return (
        individual,
        shared,
        sensitivity,
        specificity
    )

def simulate(regime, replication):

    regime_id = REGIMES.index(regime)

    rng = np.random.default_rng(
        np.random.SeedSequence([
            SEED,
            regime_id,
            replication
        ])
    )

    state = np.zeros(
        N, dtype=np.int8
    )

    last_refresh = np.full(
        N, -1, dtype=np.int32
    )

    refresh_offsets = rng.integers(
        0,
        REFRESH_INTERVAL,
        size=N
    )

    shape = (STEPS, N)

    previous_states = np.zeros(
        shape, dtype=np.int8
    )

    pre_drift_states = np.zeros(
        shape, dtype=np.int8
    )

    states = np.zeros(
        shape, dtype=np.int8
    )

    observations = np.zeros(
        shape, dtype=np.int8
    )

    individual_events = np.zeros(
        shape, dtype=bool
    )

    shared_events = np.zeros(
        (STEPS, GROUPS),
        dtype=bool
    )

    refreshes = np.zeros(
        shape, dtype=bool
    )

    ages = np.zeros(
        shape, dtype=np.int32
    )

    probabilities = np.zeros(
        (STEPS, 4),
        dtype=float
    )

    for t in range(STEPS):

        h, g, se, sp = environment(
            regime, t
        )

        probabilities[t] = [
            h, g, se, sp
        ]

        previous_states[t] = state

        # Exogenous successful refresh.
        refresh = (
            (t + refresh_offsets)
            % REFRESH_INTERVAL == 0
        )

        state[refresh] = 0
        last_refresh[refresh] = t

        refreshes[t] = refresh
        pre_drift_states[t] = state

        # Individual environmental events.
        local = rng.random(N) < h

        # Shared group-level events.
        group = rng.random(GROUPS) < g

        shared = group[GROUP_ID]

        individual_events[t] = local
        shared_events[t] = group

        # Invalidity persists unless repaired.
        state = np.logical_or(
            state,
            local | shared
        ).astype(np.int8)

        states[t] = state

        # Imperfect verifier observation.
        positive_probability = np.where(
            state == 1,
            se,
            1-sp
        )

        observations[t] = (
            rng.random(N)
            < positive_probability
        ).astype(np.int8)

        ages[t] = t-last_refresh

    return {
        "previous_states":
            previous_states,
        "pre_drift_states":
            pre_drift_states,
        "states":
            states,
        "observations":
            observations,
        "individual_events":
            individual_events,
        "shared_events":
            shared_events,
        "refreshes":
            refreshes,
        "ages":
            ages,
        "probabilities":
            probabilities
    }

print("="*70)
print("VAMP V1 - E02.1 TEMPORAL DRIFT SIMULATOR")
print("="*70)

start = time.perf_counter()

rows = []
trajectory_rows = []
validation_rows = []
event_rows = []

archive = {}

for regime in REGIMES:

    for replication in range(
        REPLICATIONS
    ):

        d = simulate(
            regime, replication
        )

        state = d["states"]
        obs = d["observations"]

        previous = d[
            "previous_states"
        ]

        pre = d["pre_drift_states"]
        refresh = d["refreshes"]

        local = d[
            "individual_events"
        ]

        shared = d[
            "shared_events"
        ][:, GROUP_ID]

        prob = d["probabilities"]

        expected_state = np.logical_or(
            pre,
            local | shared
        ).astype(np.int8)

        invalid = state == 1
        valid = state == 0

        tp = int(
            np.sum(invalid & (obs == 1))
        )

        fn = int(
            np.sum(invalid & (obs == 0))
        )

        tn = int(
            np.sum(valid & (obs == 0))
        )

        fp = int(
            np.sum(valid & (obs == 1))
        )

        eligible = pre == 0

        new_invalidations = (
            eligible & invalid
        )

        theoretical_hazard = (
            1-(1-prob[:,0])
            *(1-prob[:,1])
        )

        expected_invalidations = float(
            np.sum(
                eligible.sum(axis=1)
                *theoretical_hazard
            )
        )

        rows.append({
            "regime": regime,
            "replication": replication,
            "invalidity_rate":
                float(state.mean()),
            "refresh_count":
                int(refresh.sum()),
            "new_invalidations":
                int(new_invalidations.sum()),
            "eligible_transitions":
                int(eligible.sum()),
            "expected_invalidations":
                expected_invalidations,
            "true_positive": tp,
            "false_negative": fn,
            "true_negative": tn,
            "false_positive": fp,
            "sensitivity":
                tp/max(tp+fn, 1),
            "specificity":
                tn/max(tn+fp, 1)
        })

        for t in range(STEPS):

            trajectory_rows.append({
                "regime": regime,
                "replication": replication,
                "time": t,
                "invalidity_rate":
                    state[t].mean(),
                "observed_positive_rate":
                    obs[t].mean(),
                "mean_age":
                    d["ages"][t].mean(),
                "individual_hazard":
                    prob[t,0],
                "shared_hazard":
                    prob[t,1],
                "sensitivity":
                    prob[t,2],
                "specificity":
                    prob[t,3]
            })

        validation_rows.append({
            "regime": regime,
            "replication": replication,
            "binary_states":
                bool(np.isin(
                    state, [0,1]
                ).all()),
            "binary_observations":
                bool(np.isin(
                    obs, [0,1]
                ).all()),
            "correct_refresh_transition":
                bool(np.array_equal(
                    pre,
                    np.where(
                        refresh, 0, previous
                    )
                )),
            "correct_drift_transition":
                bool(np.array_equal(
                    state,
                    expected_state
                )),
            "persistent_invalidity":
                bool(not np.any(
                    (previous == 1)
                    & (~refresh)
                    & (state == 0)
                )),
            "valid_age":
                bool(
                    d["ages"].min() >= 0
                    and
                    d["ages"].max()
                    <= REFRESH_INTERVAL
                ),
            "correct_refresh_count":
                bool(
                    refresh.sum()
                    == N*STEPS
                    //REFRESH_INTERVAL
                )
        })

        # Event correlations are calculated
        # before conditioning on validity.

        events = (
            local | shared
        ).astype(float)

        for group in range(GROUPS):

            idx = np.where(
                GROUP_ID == group
            )[0]

            for a in range(len(idx)):

                for b in range(
                    a+1, len(idx)
                ):

                    i, j = idx[a], idx[b]

                    x = events[:,i]
                    y = events[:,j]

                    event_rows.append({
                        "regime": regime,
                        "replication":
                            replication,
                        "relationship":
                            "within_group",
                        "n": STEPS,
                        "sum_x": x.sum(),
                        "sum_y": y.sum(),
                        "sum_xy":
                            np.sum(x*y)
                    })

        for i in range(N):

            for j in range(i+1,N):

                if GROUP_ID[i] == GROUP_ID[j]:
                    continue

                x = events[:,i]
                y = events[:,j]

                event_rows.append({
                    "regime": regime,
                    "replication":
                        replication,
                    "relationship":
                        "between_group",
                    "n": STEPS,
                    "sum_x": x.sum(),
                    "sum_y": y.sum(),
                    "sum_xy":
                        np.sum(x*y)
                })

        # Save all trajectories for later
        # reproducible simulator analysis.

        for key, value in d.items():

            archive[
                f"{regime}_{replication:03d}_{key}"
            ] = value

        if (replication+1)%25 == 0:

            print(
                f"{regime:15s} "
                f"completed="
                f"{replication+1}/"
                f"{REPLICATIONS}"
            )

summary = pd.DataFrame(rows)
temporal = pd.DataFrame(trajectory_rows)
validation = pd.DataFrame(validation_rows)
events = pd.DataFrame(event_rows)

summary.to_csv(
    OUT/"replication_results.csv",
    index=False
)

temporal.to_csv(
    OUT/"temporal_results.csv",
    index=False
)

validation.to_csv(
    OUT/"trajectory_validation.csv",
    index=False
)

np.savez_compressed(
    OUT/"simulator_trajectories.npz",
    **archive
)

regime_summary = summary.groupby(
    "regime"
).agg(
    replications=(
        "replication", "count"
    ),
    mean_invalidity=(
        "invalidity_rate", "mean"
    ),
    sd_invalidity=(
        "invalidity_rate", "std"
    ),
    mean_sensitivity=(
        "sensitivity", "mean"
    ),
    mean_specificity=(
        "specificity", "mean"
    ),
    observed_invalidations=(
        "new_invalidations", "sum"
    ),
    expected_invalidations=(
        "expected_invalidations", "sum"
    ),
    eligible_transitions=(
        "eligible_transitions", "sum"
    )
).reset_index()

regime_summary[
    "observed_hazard"
] = (
    regime_summary.observed_invalidations
    /regime_summary.eligible_transitions
)

regime_summary[
    "expected_hazard"
] = (
    regime_summary.expected_invalidations
    /regime_summary.eligible_transitions
)

regime_summary[
    "hazard_absolute_error"
] = abs(
    regime_summary.observed_hazard
    -regime_summary.expected_hazard
)

regime_summary.to_csv(
    OUT/"regime_summary.csv",
    index=False
)

event_summary = events.groupby(
    ["regime","relationship"]
)[
    ["n","sum_x","sum_y","sum_xy"]
].sum().reset_index()

px = event_summary.sum_x/event_summary.n
py = event_summary.sum_y/event_summary.n

pxy = (
    event_summary.sum_xy
    /event_summary.n
)

event_summary["event_correlation"] = (
    (pxy-px*py)
    /np.sqrt(
        px*(1-px)*py*(1-py)
    )
)

event_summary.to_csv(
    OUT/"dependency_event_summary.csv",
    index=False
)

# Bootstrap independent replications,
# not individual temporal snapshots.

boot_rng = np.random.default_rng(
    SEED+1
)

bootstrap = []

for regime, g in summary.groupby(
    "regime"
):

    values = g.invalidity_rate.to_numpy()

    indices = boot_rng.integers(
        0,
        len(values),
        size=(2000,len(values))
    )

    samples = values[indices].mean(
        axis=1
    )

    bootstrap.append({
        "regime": regime,
        "mean_invalidity":
            values.mean(),
        "ci_lower":
            np.quantile(samples,0.025),
        "ci_upper":
            np.quantile(samples,0.975)
    })

pd.DataFrame(bootstrap).to_csv(
    OUT/"bootstrap_intervals.csv",
    index=False
)

# Temporal means for plotting.

curves = temporal.groupby(
    ["regime","time"]
).agg(
    mean_invalidity=(
        "invalidity_rate","mean"
    ),
    individual_hazard=(
        "individual_hazard","mean"
    ),
    shared_hazard=(
        "shared_hazard","mean"
    )
).reset_index()

curves.to_csv(
    OUT/"temporal_summary.csv",
    index=False
)

# Validation checks.

test_columns = [
    "binary_states",
    "binary_observations",
    "correct_refresh_transition",
    "correct_drift_transition",
    "persistent_invalidity",
    "valid_age",
    "correct_refresh_count"
]

tests = {
    column:
        bool(validation[column].all())
    for column in test_columns
}

tests["complete_replications"] = bool(
    len(summary)
    == len(REGIMES)*REPLICATIONS
)

tests["complete_temporal_design"] = bool(
    len(temporal)
    == len(REGIMES)
    *REPLICATIONS*STEPS
)

tests["unique_temporal_records"] = bool(
    not temporal.duplicated([
        "regime",
        "replication",
        "time"
    ]).any()
)

tests["finite_summary"] = bool(
    np.isfinite(
        regime_summary.select_dtypes(
            include=[np.number]
        ).to_numpy()
    ).all()
)

tests["sensitivity_calibration"] = bool(
    abs(
        regime_summary.mean_sensitivity
        -0.90
    ).max() < 0.02
)

tests["specificity_calibration"] = bool(
    abs(
        regime_summary.mean_specificity
        -0.95
    ).max() < 0.02
)

tests["hazard_calibration"] = bool(
    regime_summary.hazard_absolute_error
    .max() < 0.002
)

corr = event_summary[
    event_summary.regime
    == "correlated"
].set_index("relationship")

tests["shared_event_dependence"] = bool(
    corr.loc[
        "within_group",
        "event_correlation"
    ] > 0.5
)

tests["between_group_independence"] = bool(
    abs(corr.loc[
        "between_group",
        "event_correlation"
    ]) < 0.05
)

# Verify deterministic regeneration.

a = simulate("correlated",0)
b = simulate("correlated",0)

tests["deterministic_reproduction"] = bool(
    all(
        np.array_equal(a[k],b[k])
        for k in a
    )
)

# Figure 1: True invalidity trajectories.

fig, ax = plt.subplots(
    figsize=(10,6)
)

for regime, g in curves.groupby(
    "regime"
):

    ax.plot(
        g.time,
        g.mean_invalidity,
        label=regime
    )

ax.set_xlabel("Time step")
ax.set_ylabel("Mean memory invalidity")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"temporal_invalidity.png",
    dpi=600
)

plt.close(fig)

# Figure 2: Environmental hazards.

fig, ax = plt.subplots(
    figsize=(10,6)
)

for regime, g in curves.groupby(
    "regime"
):

    effective = (
        1-(1-g.individual_hazard)
        *(1-g.shared_hazard)
    )

    ax.plot(
        g.time,
        effective,
        label=regime
    )

ax.set_xlabel("Time step")
ax.set_ylabel("Effective invalidation probability")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"environmental_hazards.png",
    dpi=600
)

plt.close(fig)

# Figure 3: Dependency structure.

plot_data = event_summary.pivot(
    index="regime",
    columns="relationship",
    values="event_correlation"
)

ax = plot_data.plot(
    kind="bar",
    figsize=(10,6)
)

ax.set_ylabel("Invalidation-event correlation")
ax.set_xlabel("Drift regime")

plt.xticks(rotation=15,ha="right")
plt.tight_layout()

plt.savefig(
    OUT/"dependency_correlations.png",
    dpi=600
)

plt.close()

# Figure 4: Hazard calibration.

fig, ax = plt.subplots(
    figsize=(7,6)
)

for _, row in regime_summary.iterrows():

    ax.scatter(
        row.expected_hazard,
        row.observed_hazard,
        label=row.regime
    )

maximum = max(
    regime_summary.expected_hazard.max(),
    regime_summary.observed_hazard.max()
)*1.1

ax.plot(
    [0,maximum],
    [0,maximum],
    linestyle="--"
)

ax.set_xlabel("Expected invalidation probability")
ax.set_ylabel("Observed invalidation frequency")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(
    OUT/"hazard_calibration.png",
    dpi=600
)

plt.close(fig)

report = {
    "experiment": "V-E02.1",
    "seed": SEED,
    "memory_items": N,
    "dependency_groups": GROUPS,
    "replications_per_regime":
        REPLICATIONS,
    "drift_regimes": REGIMES,
    "time_steps": STEPS,
    "trajectories": len(summary),
    "temporal_snapshots": len(temporal),
    "memory_state_observations":
        len(temporal)*N,
    "refresh_interval":
        REFRESH_INTERVAL,
    "max_hazard_absolute_error":
        float(
            regime_summary
            .hazard_absolute_error.max()
        ),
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
print("REGIME SUMMARY")

print(
    regime_summary.round(6)
    .to_string(index=False)
)

print("-"*70)
print("DEPENDENCY EVENT SUMMARY")

print(
    event_summary[
        [
            "regime",
            "relationship",
            "event_correlation"
        ]
    ].round(6).to_string(index=False)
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
        "E02.1 VALIDATION FAILED"
    )

print("E02.1: ALL VALIDATION TESTS PASSED")
