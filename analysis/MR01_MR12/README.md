# Archived-record diagnostics (MR01–MR12)

This directory provides a read-only analysis of existing experiment records, not additional experiments. It reports the E06.1G registry's regime-specific losses and verification allocation, common-history Brier-score differences with a scenario-stratified bootstrap, and E07 semantic outcomes by verification status. Given the separate historical evidence archive it also checks historical E05.1C response consistency, E05.3 allocation and contamination, and E01.4B violation frequencies.

From the repository root, using Python with NumPy and pandas (reference analysis: NumPy 2.3.5, pandas 2.2.3):

```
python analysis/MR01_MR12/reanalyse_archives.py . scratch/MR_recheck --historical external_evidence/VAMP_E07_Evidence.zip
```

Choose a new output directory; the script refuses to overwrite an existing directory. Omit the historical option to reproduce the E06/E07-only analysis (four CSVs and the corresponding reduced JSON). The original historical companion is held separately; it is not contained in the repository. Its expected SHA-256 is recorded in the root README and enforced by the script. The archived result directory contains the full run's six CSVs and JSON.

The analyses are exploratory. They do not establish superiority, causality of cue presentation, independent execution of historical cached responses, or a new confirmatory result. No policy, simulator, verifier or model is executed. The frozen sources, archived outputs and negative results have not been modified. Numerical text formatting can vary with dependency versions.

See the root RELEASE_STATUS.md for access and rights limitations.
