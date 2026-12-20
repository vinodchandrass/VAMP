# VAMP E11 — Reproducibility bundle (author-review release candidate)
**Version:** E11 / 2026-12-19. **Status:** private, not a public repository or independently replicated release. No original experiment has been rerun.

## Two required parts
1. Extract `VAMP_E11_Reproducibility_Package.zip`; it contains this README, the manuscript/supplement PDFs and LaTeX, seven unchanged 600-dpi PNGs, nine unchanged empirical tables, source archives, scripts, benchmark evidence, frozen initial model inventory, E10 audit outputs, and a release integrity checker.
2. Obtain the **existing, unchanged** `VAMP_E07_Evidence.zip` from the author's saved files; place it next to the extracted `VAMP_E11` directory. This deliberately avoids duplicating the 106 MiB original archive across releases. Its SHA-256 must equal `aff388d67be535ecd1103849ce6a456480bdde59d261289b54967ac781abd614`.

From the parent directory, run the following cross-platform Python command (PowerShell or bash):
```
python VAMP_E11/verify_release.py VAMP_E07_Evidence.zip
```
This checks bundled hashes, the companion archive, the E05.1B frozen source/patch provenance, the original model-inventory digests and evidence-member readability. It makes no network requests, executes no experiment and does not modify the original evidence. It exits nonzero if a check fails.

## Optional independent analysis of archived records (not a new experiment)
The E10 read-only audit is supplied with its original results. To recalculate archived records, install Python 3 and pandas, NumPy and Pillow in an isolated analysis environment, then run:
```
python VAMP_E11/audit/E10/audit_records.py VAMP_E07_Evidence.zip VAMP_E11/manuscript VAMP_E11/scripts E11_recheck
```
The checker does not import or call any VAMP experiment code. It checks all nine table CSVs and printed table bodies, reconstructs fictional record outcomes, and recomputes the E05.3 paired contrasts. Bootstrap bounds for Table 03 are matched to the archive, not newly sampled. The original analysis output is preserved in `audit/E10`.

## Manuscript
Compile with a standard TeX Live or MiKTeX installation, with the working directory set to `VAMP_E11/manuscript`.
```
pdflatex manuscript.tex
pdflatex manuscript.tex
pdflatex Supplementary_notes.tex
pdflatex Supplementary_notes.tex
```
The figure generator is archived unchanged and requires a copy of the companion evidence archive in the manuscript directory. Figure regeneration is optional; released images and empirical tables are already included intact. Do not overwrite the original release when exploring changes.

## Original source & evidence
- `experiment_index.csv` maps the completed experiment families to original source archives and archived outputs; the member indexes give exact archive member names.
- Earlier V1 and V5 source layouts are retained in `source_archives/`. Some historical ZIP members contain Windows-style separators; interpret these as directory separators on other platforms. The two versioned local evaluation families use original Anaconda environment conventions.
- `scripts/` contains separate original late-stage scripts. Do not launch them as an audit; some launch LLMs or executable probes. Existing E05.1B protocol prevents automatic rebuilding.
- `benchmark/` includes the historical claim list and E05.1B patch-link provenance audit; candidate inventory and patches are in the unchanged VAMP_Change_Evidence archive. All 11/11 linked candidate entries match their archived patch hashes (eight unique patches; the other 11 candidate entries have no commit link).
- `metadata/` contains the archived V1 environment manifest and initial E04.1C model inventory including full digest and quantization. Later inference records identify model tags, not per-call digest attestations. The original provider discovery disclosed failures, not credentials. No credentials or downloaded model weights are needed for record analysis.
- `manifest.sha256` is a release integrity manifest (not a signature or DOI). Source archive duplicates are retained as historical artefacts, rather than merged into an unverified executable project.

## Scientific and release boundaries
The package supports inspection and numerical reconciliation of archived records, not an independently replicated integrated V5 architecture. E04 judgments are stored executable results; E05.2 and E05.3 use controlled fictional records, not natural-world deployment. NoMemory and TTL adverse comparisons and the E05.3 cue mismatch remain in the manuscript. Original Anaconda environment coverage is incomplete for the distinct old/new snapshots, hardware and later per-call model digests; exact dependency reconstruction may require the author's machine. Public release requires a licensing/redistribution review of upstream patch materials, selection of code/data licenses, repository/accession, author details and declarations. No release or submission has been performed.
