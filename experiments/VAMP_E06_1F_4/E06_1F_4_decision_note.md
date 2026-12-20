# E06.1F.4 — validation-based decision note

20 December 2026

The original VAMP V5 architecture is retained. The proposed sequential
lookahead approximation failed to improve mean validation loss over
immediate VOI with reservation across both event conditions. This is
a useful negative finding. It is not a basis for redesigning V5 or
repeatedly tuning the validation set.

## Candidate selected for independent confirmation (proposed)

Advance immediate VOI with reservation (depth=0, price=1.5) as the
pragmatic primary candidate, with sequential VOI (depth=2, price=1.5)
as a prespecified secondary comparison. Keep validation-selected TTL
(age threshold=7, cap=2 checks per step) as the primary comparator.
The choice to promote immediate VOI is explicitly made after observing
validation, but before generating any independent test data.
This amends the earlier draft protocol, which centred the sequential
candidate. The proposal is not a frozen protocol.

Retain the no-reservation and no-shared-shock ablations, controlled
no-verification, budget-spread random acquisition, and unconstrained
AlwaysVerify. Include both observation conditions. State the common
budget cap and observed checks rather than asserting exact equality.

## Next gates

1. Verify the development/validation run in the user's local environment.
2. Complete F.5–6 integration and finalize an immutable test protocol.
   Use a new test seed namespace and lock sample size, primary estimand,
   analysis code and source/config hashes. The 100-scenario target
   remains provisional. Choose the final size based on a scientifically
   meaningful loss difference and precision, not on validation p-values.
3. Generate and execute the independent test partition once, with
   no policy/config changes based on its results.
4. Separately evaluate the selected policies on actual semantic
   tasks with local LLMs, common prompt conditions, evidence-use
   decisions and token/latency accounting. The registry simulator
   alone cannot validate real LLM reasoning.

The current package intentionally has no test partition generator or
held-out execution command. The numerical results are validation
evidence only.
