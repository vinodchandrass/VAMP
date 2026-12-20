# E06.1F–G refinement protocol — draft for review

## Scientific question

Can coherent validity inference and forward-looking evidence acquisition
reduce long-horizon decision loss at a fixed verification budget, when
the terminal rule and evidence interfaces are held constant?

E05.3 remains a negative result: original VAMP loss 2293 versus TTL
1922 at equal verification counts; retrospective terminal control
gave 1042 versus 998. The six scenarios are diagnostic only. Neither
comparison establishes a general causal effect or equivalence.

## Stage gates

F.1: source consolidation and design review.
F.2–3: exact validity inference primitives and analytical checks;
independent parameter estimation and empirical calibration still due.
F.4: compare immediate lookup value with a derived finite-horizon
approximation of expected future refresh value and budget opportunity
cost. Count immediate risk reduction once; do not call the approximation
globally optimal. Match candidate sets across acquisition comparisons.
F.5: apply the same terminal rule to all controlled acquisition
policies, with consistent exact evidence handling. For an unverified
registry value, compare p_invalid * wrong_cost with abstention_cost;
for an authoritative lookup, use the verified value. This rule depends
on the exact-value, additive-loss task assumptions.
F.6: integration tests, validation selection, immutable config/source
hash release, then E06.1G held-out execution.

## Scenario design

Development, validation and test must use disjoint seeds and scenario
identifiers, with a different namespace from E05.3 (seed 20261219+rep).
Provisional counts: 60 development, 30 validation, 100 test; freeze
counts before test generation after estimating required precision
from development/validation variation. No held-out labels are used
for configuration selection. Keep the same scenario per policy within
a matched comparison. The unit of analysis is scenario, not individual
query, time step, or model-duplicated deterministic acquisition.

Controlled registry: six items, two independent groups of three,
persistent invalidations until refresh, 24 steps, two current targets,
loss weights 5/10/20, abstention 3, unit verification cost, total
budget at most 12, at most two checks per step. AlwaysVerify is an
unconstrained reference. Verify budget compliance and report actual
checks (a budget cap is not necessarily equal expenditure).

Include two conditions: (1) hidden shocks, with only history and
current task available to policies; (2) explicitly observable event
signals, generated with imperfect information before the decision
and provided identically to all methods that use context. Event
labels must not be aliases for hidden current state or future
changes. Distinguish observed signals, latent shocks and verification
outcomes in logs. A shared shock changes an entire group; individual
local changes may differ by item type. Parameter hypotheses must be
estimated or predefined using development only, with a transparent
fit-data/evidence contract. Simulator truth is allowed only for
development calibration if explicitly labelled supervised and for
offline scoring. Separately evaluate a permitted-observation-only
calibration condition if claiming deployable estimation.

For estimator comparisons, use identical pre-acquisition candidate
histories under an exogenous, common verification schedule. This
avoids comparing different post-selection unverified subsets.
Report Brier score, log loss, calibration bins and discrimination
with scenario-clustered uncertainty and late-horizon results.
Report policy-conditional calibration separately.

## Primary comparisons

Primary estimand: paired total loss difference refined VAMP minus
validation-selected TTL under a common controlled terminal rule and
common budget, evaluated on independently held-out scenarios. Loss
includes wrong answers, abstentions and charged verifications.
Report coverage, selective error where defined, stale reuse,
contamination, check timing, acquisition calibration, and budget use.
No equivalence claim from a nonsignificant difference.

Secondary: original E05.3 acquisition with controlled terminals;
Independent, Dependent, Reuse, Random; common controlled immediate
VOI; refined sequential VOI; component ablations (event profile,
shared model, future value, budget opportunity cost). Include a
budget-spread random policy and a validation-selected TTL, rather
than exclusively the original early-spending random comparator.
Preserve literal original policies separately from strengthened
baselines. Give validation-selected comparators the same declared
tuning budget. Compare only using identical observable inputs and
verification unit cost.

Report paired mean difference and scenario-clustered bootstrap
intervals. State assumptions for hypothesis tests. Do not count
deterministic policy schedules independently for two LLMs. Report
performance across shift conditions instead of claiming universal
dominance. Any superiority claim requires supported uncertainty
and predeclared primary evaluation; retain negative outcomes.

## LLM confirmation

The controlled registry test diagnoses acquisition and terminal
control under exact values; it is not independent LLM reasoning.
After validation and freeze, perform a separate matched LLM
evaluation using the existing LocalLLM backend, two available models,
common prompt templates/operational information, explicit decision
interface, recorded parser and semantic failures, and token/latency
accounting. Include semantic tasks where the LLM must reason over
accepted evidence rather than merely echo an integer. Fix the number
of trajectories and model calls before execution. Do not view the
test outcomes when tuning prompt or policy.

## Status

This is a design draft, not a frozen final protocol. The event
generator, fit procedure, sequential allocation rule, comparator
tuning, sample sizes, and LLM validation sample must be implemented
and locked in subsequent stages. No held-out experiment is authorised
by this package alone.
