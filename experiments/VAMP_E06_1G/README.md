# VAMP — E06.1F.5–F.6 / E06.1G

This checkpoint completes the controlled-terminal registry integration
and prepares independent confirmation. No independent test scenarios
have been generated here. Thirty-seven analytical tests passed, and the
freeze/execution path was smoke-tested using three development fixtures
only. The previous core and F.4 archive and all outputs remain unchanged.

## Local instructions

Download VAMP_E06_1G.zip and save it in D:\VAMP. Then use Anaconda
PowerShell Prompt:

    conda activate vamp_research
    Set-Location D:\VAMP
    if (-not (Test-Path "D:\VAMP\VAMP_E06_1G.zip")) { throw "Download the ZIP first" }
    if (Test-Path "D:\VAMP\VAMP_E06_1G") { throw "Destination exists; do not overwrite" }
    Expand-Archive -LiteralPath "D:\VAMP\VAMP_E06_1G.zip" -DestinationPath "D:\VAMP" -ErrorAction Stop
    Set-Location "D:\VAMP\VAMP_E06_1G"
    python -B -m unittest discover -s V5/tests -v

Expected 37 tests, OK. Then freeze using the actual local F.4 results:

    python -B V5/scripts/E06_1G_confirm.py --freeze --development-dir "D:\VAMP\VAMP_E06_1F_4\local_results"

Expected E06.1G PROTOCOL FROZEN, Hold-out scenarios generated: 0,
source and config PASS, SHA256 checksum. Do not overwrite a frozen
directory. If your actual F.4 results are in another directory, specify
that path instead. Freeze checks source files beside the result directory;
do not move just the results without their original package.

Read E06_1G_protocol.md and the generated frozen/frozen_protocol.json.
Once you accept the recorded protocol, execute only once:

    python -B V5/scripts/E06_1G_confirm.py --run --out independent_results

Expected 180 scenarios, 360 paired condition instances, 3600 policy
trajectories, 172800 task outcomes, 17280 calibration records (not
independent observations), budget integrity PASS, 0 new LLM calls.
The final marker is E06.1G INDEPENDENT REGISTRY EVALUATION COMPLETED.

The package will not overwrite existing freeze or output directories.
On failure, retain partial outputs and report the exact error. Do not
retry a completed independent run or change a policy after test access.
The run reads parameters from your local fit manifest, not from a
new fit. The same local Python/NumPy runtime is required.

## What remains

This is a controlled registry evaluation under the specified simulator
population. It cannot substitute for semantic, actual LLM-agent validation.
After the independent run, report all results including negative findings.
Real LLM evaluation will use a separate fixed plan and common evidence
interfaces; do not rerun previously completed LLM experiments.
