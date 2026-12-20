# E06.1G frozen registry confirmation protocol (V1)

## Purpose and scope

The primary comparator is validation-selected TTL, sharing a controlled
terminal rule and joint validity filter with immediate VAMP. This tests
acquisition quality under a common budget cap, not all aspects of a deployed
agent. Earlier F.4 results determined the policy selection, but the
independent partition has never been generated. Original E05.3 negative
findings remain unchanged.

## Frozen decisions

- Primary candidate: immediate VOI, opportunity price 1.5.
- Primary comparator: TTL age threshold 7, per-step cap 2.
- Secondary sequential candidate: depth 2, price 1.5.
- Common budget cap 12, horizon 24, six items in two groups, two targets per step,
  unit verification cost, wrong-answer weights 5/10/20, abstention cost 3.
- AlwaysVerify is an unconstrained reference. Actual checks can differ below cap.
- Identical current task/evidence interface and risk-sensitive terminal rule.
- Read five hazard hypotheses and task frequencies directly from the user's
  completed F.4 manifest; no refitting. The estimated hazards use supervised
  simulator labels, not deployment-grade estimation.
- Forward projection is approximate, not globally optimal.
- Tie rule amended before test: among positive scores within 1e-10 of maximum,
  select lowest item ID. This resolves numerical order ambiguity without tuning;
  the previously selected configuration remains unchanged. No validation rerun.
- The generation mechanism is the same as F.4, but uses a disjoint test stream
  namespace 81750329 and separate random policy streams. There are no changes
  to prior development configurations or outcomes.
- Sample: 180 independent scenarios (60 stationary, 60 abrupt, 60 bursty),
  each with hidden and noisy-signal conditions. The two conditions share a
  scenario and are not independent. The reference validation SD of paired
  scenario-average immediate-minus-TTL loss is 18.0711. A nominal normal
  95% half-width is 1.96*18.0711/sqrt(180)=2.64 loss units, below a proposed
  precision target of 3. This is a planning calculation, not a bound or
  a power guarantee. No adaptive stopping or sample enlargement is authorized.

## Primary analysis

For each scenario take the mean of total loss differences (VAMP minus TTL)
over hidden and signal conditions. Primary estimand: equally regime-weighted
mean of these paired differences. All checks, wrong answers and abstentions
are charged. The 95% percentile interval uses 20,000 bootstrap resamples
within the three strata, preserving both matched conditions per scenario.
If the whole interval is below zero, evidence favours lower loss in the
specified simulated population; if above zero, evidence favours TTL;
otherwise report inconclusive, not equivalence. No external LLM claims.

Secondary intervals are exploratory and unadjusted. Report separate
conditions, sequential comparison, reservation and shared-shock ablations.
Include random-spread, no-verification with controlled terminals, and
unconstrained verification. The exact original E05.3 implementation is
retained as a prior experiment rather than rerun in this protocol. Common
pre-acquisition histories compare calibration of the joint and conditionally
independent estimators; report Brier, log loss, AUC, and late-horizon results.
The independent comparator retains shared model uncertainty, so the
ablation isolates conditional shared shocks rather than all dependencies.

## Integrity and release

Freeze checks the original local source hashes, development manifest,
validation configurations, mean losses and runtime. Freeze produces a
checksummed JSON before the test generator is called. Run verifies that
checksum, source hashes and runtime, creates a new output directory only,
and writes all per-trajectory and calibration rows with summary. No
held-out feedback can change the policy. Preserve any negative finding
and any partial execution logs. A partial failed run needs investigation
before resumption; never silently rerun a completed held-out experiment.

The next separate scientific task after independent controlled registry
confirmation is matched semantic LLM-agent execution with two local models,
explicit evidence use and cost accounting. No LLM calls are made here.
