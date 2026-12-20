# E07 final semantic validation (V1)

No E06 result is rerun or used to tune the selected rules. The local E06
frozen source hashes and completed registry report are checked before E07.
Two fixed local Ollama models (llama3.2:3b and qwen3:4b) are identified by
content digest and server version. The user must have both installed; no
automatic downloading occurs. The source/runtime/digests and fit are
frozen before creating semantic scenarios.

The new test stream contains 12 distinct 24-step scenarios (four per
regime), two matched environmental conditions and two matched policies.
For each current task, a deterministic projection of the versioned record
provides three fields (capacity, lead time and clearance). Independently
generated requests require ordered rule application to decide approval
or denial and its reason. Three fictional operational contexts are used
with the same rule semantics. The task answer may remain unchanged even
when memory is stale; measure both semantic loss and stale use. No real
service is accessed or action executed. Prompt schema and temperature 0
are fixed. Both policies use the same explicit terminal gate, same budget
cap 12, exact lookup and same posterior filter; the LLM only reasons over
accepted evidence. No true answer, freshness indicator, policy name or
future state enters the prompt. The LLM does not choose acquisition nor
update its own persistent memory. Thus this is matched semantic execution
within a controlled agent pipeline, not a free-running end-to-end agent or
a real-world external benchmark.

Wrong or missing semantic answer (decision AND ordered reason) incurs
the corresponding original per-item weight. Gate abstention costs 3,
each lookup costs 1. Any missing/malformed slot is charged as an error;
transport failures stop execution and are not silently scored. Separately
score evidence-conditioned answer correctness, semantic correctness
against current ground truth, stale evidence use, coverage and tokens.
Both model and condition are repeated within each independent scenario.

Primary descriptive endpoint: mean paired semantic total loss difference
(VAMP Immediate minus TTL), averaged over both models and conditions
within each scenario. Use an exploratory stratified percentile bootstrap
interval, 20,000 draws, 12 independent scenarios. This small fixed sample
is a feasibility-oriented semantic evaluation, not powered superiority
or noninferiority inference. Per model/condition summaries are descriptive.

96 matched policy trajectories, 4,608 item outcomes, at most 2,304
logical LLM calls (one batched call per step with accepted tasks).
Cache exact prompt/schema/options/model digest only, once per unique
request. Identical logical requests share one physical response by design;
count logical calls/tokens separately from physical completed calls.
This is not independent repeated LLM sampling. SQLite stores every
completed response. Stop and resume using exactly the same command
after correcting transport failures; a request interrupted before
durable commit may require repeating that one request. Do not launch
concurrent runs. Do not change the model tag, seed, prompt, config or
sample after freeze, and do not rerun a completed experiment.
No claim of deterministic reproducibility across different hardware.

No held-out E07 scenario or real LLM call was executed during package
construction. Unit tests use controlled fixtures only. Actual model
availability, response compatibility and runtime are checked locally.
