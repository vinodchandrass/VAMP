# VAMP E07: final semantic LLM execution

This package preserves E06.1G and its fitted model and selected configurations.
The two frozen policy source modules are copied byte-for-byte. The package has
36 unit tests and a complete mock execution on development fixtures. Neither
actual E07 held-out scenarios nor actual local LLM calls were made here.

## Run on Windows

Save VAMP_E07.zip directly to D:\VAMP. In Anaconda PowerShell Prompt:

    conda activate vamp_research
    Set-Location D:\VAMP
    Test-Path "D:\VAMP\VAMP_E07.zip"

If True, extract once into a new directory:

    if (Test-Path "D:\VAMP\VAMP_E07") { throw "Destination already exists" }
    Expand-Archive -LiteralPath "D:\VAMP\VAMP_E07.zip" -DestinationPath "D:\VAMP" -ErrorAction Stop
    Set-Location D:\VAMP\VAMP_E07
    python -B -m unittest discover -s V5/tests -v

Expected 36 tests, OK. Ensure Ollama is running, and both llama3.2:3b and
qwen3:4b are installed:

    ollama list

Freeze:

    python -B V5/scripts/E07_semantic.py --freeze --registry-dir "D:\VAMP\VAMP_E06_1G"

Expected E07 PROTOCOL FROZEN, actual model digests, semantic scenarios
generated: 0. This verifies your original completed E06 report, frozen
checksum, source hashes and environment. It does not regenerate E06 results,
fit parameters, or call model inference. If models are missing, inform us
before changing model identities.

Once the protocol is accepted, execute:

    python -B V5/scripts/E07_semantic.py --run --out semantic_results

Expected 12 independent scenarios, 96 trajectories, 4608 item outcomes,
budget integrity PASS, E07 SEMANTIC LLM EVALUATION COMPLETED. The maximum
is 2304 logical model calls (often fewer with abstentions and exact prompt
cache); actual unique requests printed at start. Runtime depends on local
hardware; expect a potentially long run. Calls are sequential model by
model; do not open a second simultaneous run.

If interrupted by a transport failure or user stop, preserve the existing
semantic_results directory and run the same command again only after
correcting the issue. Cached completed responses are not repeated; the one
in-flight request lost before commit may be repeated. A completed report
blocks rerun. No silent retuning or automatic model replacement.

The result directory includes raw responses in responses.sqlite, the
deterministic evaluation plan (includes truth for offline scoring only),
per-task and per-turn CSV files, policy summaries, paired descriptive
interval and final report. Return the entire result directory plus frozen
manifest for reproducibility. No credentials are collected; requests go
only to localhost:11434. The E06 result archive may be provided separately
for manuscript synthesis.

Read E07_protocol.md for scientific scope and limits. This is controlled
semantic execution with actual LLMs, not unrestricted autonomy or a
field-deployment benchmark.
