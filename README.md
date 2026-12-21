# VAMP reproducibility repository

**Project:** Validity-Aware Memory and Revalidation Policy (VAMP).

This repository assembles the completed research programme without altering frozen experiment sources, archived results or earlier negative findings. The repository is publicly visible. It is an archival reproducibility resource, not a claim of complete self-contained or independently replicated execution. The current publication source is maintained separately. Preserve the original research directory.

## Contents

| Location | Purpose |
| --- | --- |
| `historical/VAMP_E11/` | Earlier E01–E05 evidence crosswalk, unchanged source archives, metadata/environment manifests, empirical tables, figures, E10 read-only record audit |
| `historical/browsable_source/` | Unchanged Python members from the earlier source ZIPs, exposed for inspection (not a merged executable deployment) |
| `experiments/VAMP_E06_1F_core/` | Validity-filter implementation and tests |
| `experiments/VAMP_E06_1F_4/` | Development/validation code, reference-run results and test reports |
| `experiments/VAMP_E06_1G/` | Independent confirmation code, protocol and tests |
| `experiments/VAMP_E07/` | Frozen semantic LLM evaluation code, protocol and tests |
| `results/E06_1G/` | Final independent registry frozen protocol, 3,600 trajectory records, 17,280 matched-history predictions, summaries |
| `results/E07_semantic/` | Final semantic experiment frozen protocol, stored plan, cached responses, 4,608 task outcomes, aggregates |
| `results/*_Final_Results.zip` | Exact original uploaded final archives |
| `manuscript_tables/` | Three archived numerical tables for registry and semantic evaluations |
| `analysis/MR01_MR12/` | Read-only archived-record diagnostic script, six derived CSVs, and diagnostic metadata |
| `tools/verify_repository.py` | Read-only byte integrity and final evidence linkage checks |

Historical filenames starting E07 in the older E11 bundle refer to its **earlier evidence archive**, not the later E07 semantic experiment.

## Start with integrity checks, not experiments

With Python 3 installed, execute from this repository's root:

```
python tools/verify_repository.py
```

The checker verifies the consolidated manifest, legacy and frozen source hashes, result archive CRCs, frozen-protocol linkage, expected record counts and budget consistency. It makes no network requests, does not launch an LLM or simulation, and never changes archived results. A local pass is not a complete experimental replication.

For the historical E01–E05 archived-record audit, obtain the original separately retained `VAMP_E07_Evidence.zip` (110,952,635 bytes per saved file metadata). Its expected SHA-256 from the E11 release is:

```
aff388d67be535ecd1103849ce6a456480bdde59d261289b54967ac781abd614
```

Place it in the Git-ignored `external_evidence/` folder. The large original archive is intentionally excluded from ordinary Git history. Confirm its integrity with:

```
python tools/verify_repository.py --require-external
python historical/VAMP_E11/verify_release.py external_evidence/VAMP_E07_Evidence.zip
```

For the older E10 archived-record numerical audit (requires pandas, numpy, Pillow):

```
python historical/VAMP_E11/audit/E10/audit_records.py external_evidence/VAMP_E07_Evidence.zip historical/VAMP_E11/manuscript historical/VAMP_E11/scripts scratch/E11_recheck
```

The historical reproduction commands and provenance are preserved in `historical/VAMP_E11/README.md` and `experiment_index.csv`. Follow the package-specific README for any future development; do not rerun a completed experiment or overwrite final raw data. E06.1F.4 carries the archived reference development run, while the E06.1G freeze contains the subsequently selected local fit and hashes. The author's actual local development/validation outputs are not independently present here.

## Additional archived-record checks

See `analysis/MR01_MR12/README.md` for the diagnostic script and archived aggregate outputs. The E06.1G and E07 analyses use repository records; the E01/E05 diagnostics additionally require the external historical companion. These are post-hoc checks, not new experiments.

## Scientific summary

- E06.1G used 180 independent paired scenarios. Mean loss: immediate VAMP 87.375, TTL 89.461; paired difference -2.086, 95% interval [-4.503, 0.286]. No superiority or equivalence conclusion.
- E07 used 12 independent scenarios with two local LLMs: 96 trajectories, 4,608 task outcomes and 996 distinct completed cached physical inference calls. Mean loss: VAMP 239.104, TTL 225.438; exploratory paired difference +13.667, interval [2.75, 24.48]. Not an independent confirmatory superiority test. Acquisition remains an external frozen controller.
- Improved common-history validity prediction does not imply better end-to-end semantic decisions. Results are not pooled across distinct protocols. Earlier unfavorable findings remain in the historical material.

## Release and licensing

See `RELEASE_STATUS.md`. Public visibility is not a licence grant. A source/data rights and privacy review is still required, particularly for the existing third-party historical patch/evidence material. Do not redistribute that material or publish the external archive without the necessary permissions; restrict access to any material whose disclosure is not authorized. No persistent archive accession or DOI has been assigned.
