# VAMP — E06.1F.4: development calibration and evidence allocation

This standalone checkpoint preserves the previously reviewed validity core
byte for byte and adds a development-only planner, calibration routine,
and controlled-terminal registry experiment. It does not alter D:\VAMP\V1,
D:\VAMP\V5, or the earlier F.2–3 package.

## Run locally (Windows, Anaconda PowerShell Prompt)

Download and extract VAMP_E06_1F_4.zip to a new directory, then run:

    conda activate vamp_research
    $zip = "$HOME\Downloads\VAMP_E06_1F_4.zip"
    $dest = "D:\VAMP\E06_1F_4"
    if (Test-Path $dest) { throw "Destination already exists" }
    Expand-Archive -LiteralPath $zip -DestinationPath $dest
    Set-Location "$dest\VAMP_E06_1F_4"
    python -B -m unittest discover -s V5/tests -v
    python -B V5/scripts/E06_1F_4_development.py --out local_results

Expected: 32 tests, OK; development 60, validation 30, held-out 0;
1260 controlled policy trajectories, 2880 common-history calibration
records, and E06.1F.4 DEVELOPMENT AND VALIDATION COMPLETED.

The experiment creates only local_results and refuses to overwrite an
existing output directory. The supplied reference_results directory is
the actual execution performed before delivery, not a template. It
contains all per-scenario results, calibration metrics, model hypotheses,
source SHA-256 hashes, selected validation configurations and report.

NumPy is the sole non-standard dependency. Neither Ollama nor network
access is required. Model and task simulation use NumPy's seeded RNG;
compare Python/NumPy versions in fit_manifest.json if local values differ.

## Methodological decisions

The six-item, two-group, 24-step registry has persistent invalidations
and exact lookup. Development and validation each contain equal numbers
of stationary, abrupt and bursty regimes. The 30 validation scenarios
are evaluated under two paired conditions: latent shocks (hidden) and
imperfect alerts (signal); they are not 60 independent scenarios.

The approximate filter uses five sampled conditional hazard models.
Local-event and shared-shock labels are read only during supervised
simulator development calibration. The conditional event model is
pooled across regimes and is not guaranteed calibrated under shift.
No deployment-grade estimator is claimed. The conditional
model-averaging approximation does not model the generative likelihood
of the public alert itself. Future no-observation projections use the
unconditional default hazard, without accessing future alerts or
future tasks.

All acquisition policies share the same terminal risk comparison and
authoritative lookup interface except the explicit no-shared-shock
ablation, which changes the validity estimator while preserving the
same terminal rule. The label Reuse in the report denotes **no
verification with controlled terminals**, not unconditional reuse.
The TTL comparator selects by confirmation age; candidate grid covers
three age thresholds and one/two checks per step. All checks are
charged. AlwaysVerify is a resource-unconstrained reference.
The common budget cap is 12; actual checks need not be identical.

The immediate acquisition score is expected Bayes risk reduction
after exact lookup and posterior refresh, minus both the lookup cost
and a budget opportunity charge. The sequential approximation additionally
includes expected risk reduction over the next d steps, with future
task frequencies fitted using development. Both branches assume no
subsequent acquisitions or future alerts; the score is not exact
finite-horizon dynamic programming. The opportunity charge is
a declared heuristic, not a theorem. The current term is counted only
once, and the final-step projection is zero.

The 6 sequential and 6 TTL configurations were enumerated before
running validation; the immediate grid has 3 configurations. One
configuration per family is chosen by equal weighting of the two
paired validation conditions. Ablations are fixed at the selected
sequential configuration with one mechanism removed; they are not
separately tuned. The source selection and all negative results are
retained. Further optimisation against these validation results
would require a new development/validation cycle; none is proposed.

## Scope of evidence

This is a controlled exact-value decision study, not an LLM-agent
experiment. No external LLM calls or held-out tests are made. The
same pre-acquisition common histories support a fair comparison of
joint and conditionally independent estimators. Shared model
uncertainty is retained in both. Calibration is descriptive and
uses validation scenarios. Validation-based configuration selection
makes performance estimates optimistic. Do not interpret the
reported gaps as independent superiority or equivalence results.

The previous E05.3 negative result remains unchanged.
