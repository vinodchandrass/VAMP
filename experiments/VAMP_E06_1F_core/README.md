# VAMP — E06.1F.1–3: source consolidation and validity core

Date: 20 December 2026

This package is a separate implementation checkpoint for the existing
VAMP V5 architecture. It does not modify or rerun E01–E05. The 19
uploaded Python files were syntactically parsed without importing
them or executing their experiments. Source hashes are recorded in
source_review_sha256.txt.

## Scientific continuity

- E02.2: retain the persistent invalidity transition and reset logic.
- E02.3A: retain finite-state posterior observation updates and
  additive terminal Bayes risk.
- E02.3B: retain Bayesian model averaging and conditional group
  beliefs, replacing the risk-only observation branch with exact
  authoritative observation followed by refresh for this registry.
- E02.5: retain the distinction between an imperfect verifier
  and independently adjudicated evidence.
- E01.1/E01.3/E01.4C: retain expected posterior risk and budgeted
  lookahead foundations. The new core supplies one-step VOI only.
- E05.3: retain the original benchmark and results without changes.

The old experiment scripts are not imported: many create output
directories and run analyses at module scope. The new module is
import-safe. Its state denotes INVALIDITY; the existing memory_store
stores VALIDITY, so the future adapter must pass 1 - p_invalid.
It must not update confirmed_at after probabilistic inference alone.

## Files

- V5/src/e06_validity_core.py: exact grouped-state transition,
  prediction, conditional updating, model weights, authoritative
  refresh and exact-value decision/VOI primitives.
- V5/tests/test_e06_validity_core.py: analytical regression tests.
- E06_1F_protocol_draft.md: experimental design and remaining gates.
- source_review_sha256.txt: hashes of all 19 reviewed input files.
- test_report.txt: local test execution record.
- SHA256SUMS.txt: hashes of the package contents (excluding itself).

## Run in a separate directory on Windows

Download the archive. In Anaconda PowerShell Prompt:

    conda activate vamp_research
    $zip = "$HOME\Downloads\VAMP_E06_1F_core.zip"
    $dest = "D:\VAMP\E06_1F_core"
    if (Test-Path $dest) { throw "Destination already exists" }
    Expand-Archive -LiteralPath $zip -DestinationPath $dest
    Set-Location "$dest\VAMP_E06_1F_core"
    python -B -m unittest discover -s V5/tests -p "test_e06_validity_core.py" -v

If the browser saved the archive elsewhere, change only $zip. Expected:
21 tests, OK. NumPy is the sole non-standard Python dependency.
The tests use analytical fixtures, not the six E05.3 scenarios,
and make no LLM calls. This isolated test does not establish empirical
superiority, calibration, integration with the SQLite memory store,
or correctness of a sequential planning objective.

## Implementation scope

The transition accepts explicit event classes and heterogeneous local
rates. Event profiles and prior weights are deliberately supplied by
the caller: no empirical hazard parameters have been fitted. Within
a group, an independent local shock and a shared group event can
invalidate currently valid items. This model assumes persistent
invalidity until an authoritative refresh and conditional group
independence given a fixed model hypothesis and observed context.
It is not a general typed graph solver. The between-model variance
is not a full uncertainty interval. Perfect lookup is distinct
from imperfect verification. An impossible observed outcome raises
an error rather than manufacturing a posterior.

Do not evaluate the held-out test set yet. The next stage is
development-only hazard estimation and sequential verification
allocation, followed by validation and configuration freeze.
