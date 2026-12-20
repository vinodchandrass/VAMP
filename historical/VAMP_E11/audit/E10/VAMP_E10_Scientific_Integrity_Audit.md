# VAMP E10 — Scientific integrity and claim-to-evidence audit
**19 December 2026 | E09 manuscript | archived-record analysis only**

## Decision
**Numerical reconciliation: PASS (44/44 defined checks). Scientific claim scope: conditional. Public release / submission readiness: OPEN.** No LLM inference, package probes, simulation generation, original policy execution or new experiment was run. Exact statistics were calculated on existing logged outcomes.

## Audit coverage
| Item | Result |
|---|---|
| Nine empirical CSV tables, 67 total rows | All values reconciled at numerical tolerance (Table 03 interval endpoints compared with saved bootstrap estimates, not independently recomputed) |
| Nine corresponding LaTeX bodies | All rows match CSV to displayed precision |
| E04.3R | 320 archived calls, 640 choices; recorded counts and loss decomposition; no executable revalidation |
| E05.1B–C | 21 accepted tasks (10 invalidated; 11 retained; seven change commits); 96 calls and 504 choices; zero differences between recorded outcome and prior cached test outcome for selected implementation |
| E05.2 | 504 archived calls, 2,016 choices; independently decoded response, scored against frozen truth, checked stale flags, lookups and loss |
| E05.3 | 108 trajectories, 2,592 calls, 5,184 choices; independently decoded response, checked logged check targets and authoritative values, reconstructed stored memory and supersession, verified stale flags, budget, loss, contamination |
| E05.3 statistical inference | All eight paired contrasts, exact sign-flip and Holm values reproduced; environmental seeds as units |
| Key controlled results | E01.2, E01.4B, E01.5B, E02.2B, E02.3A, E02.3C, E03.5 verified from trial-level data |
| Source integrity | E04.3R and all three E05 evaluation scripts exactly match recorded SHA-256; E05.1B benchmark matches E05.1C recorded SHA-256 |
| Mathematics | E01.4A exact rational calculation reproduces risks 10, 9.8, 6.6 and net two-check benefit 1.4. Manuscript threshold, TV inequality and three-age identification reviewed algebraically; no formal proof assistant used. |
| Seven PNG figures | PNG integrity and metadata 599.9988 dpi (600 dpi rounded); not regenerated or independently pixel-to-data traced |

## Important verified results
- E01.2: at maximal correctly specified correlation, mean expected loss is reduced by 29.71036%; misspecification at zero correlation increases mean loss.
- E01.4B: ordinary diminishing-return violations 43,838/240,000 (18.27%); adaptive violations 117,637/420,000 (28.01%). These comparisons are nested rather than independent.
- E01.5B: harmful comparisons: BMA 2,152/8,100 (26.57%), overconfident 3,459/8,100 (42.70%), finite-model robust comparison 0/8,100. No out-of-family guarantee.
- E04.3R: restricted fixed/adaptive dependency variants both 40/40 on new snapshot with 16 checks, AlwaysVerify 40/40 with 40 checks. Eligibility differs; cannot attribute the effect solely to inference.
- E05.1C: equal option availability, Dependent loss 294 vs Independent 323; Random 280 and NoMemory 213 are better. AlwaysVerify 366.
- E05.2: Gated 1,182 vs Random 1,183, Independent 1,233 and AlwaysVerify 991 (different budget); Gated stale=44 vs Independent stale=36.
- E05.3: VAMP 2,293 vs Independent 2,380 (3.66% lower), TTL 1,922 (19.30% higher loss for VAMP), AlwaysVerify 757 at four times the VAMP checks. VAMP 313/576 correct and 157 stale, TTL 379/576 correct and 129 stale. The six environmental seed units have minimum attainable two-sided exact p=.03125; smallest observed Holm p=.25. No statistically significant adjusted comparison.

## New audit finding: quantified prompt confound
The E09 manuscript already describes a checked-record presentation inconsistency. The archived E05.3 prompts and protocol states now quantify it: **38 Independent and 40 Dependent checked-and-changed items** have an old historical value and a corrected authoritative value in the same prompt while assigning zero estimated historical invalidity. Each policy uses 144 checks across 12 trajectories, hence these are 26.39% and 27.78% of their checks respectively. A zero probability may be appropriate for the newly confirmed value, not for the old value printed alongside it. The VAMP/NoReserve prompts suppress checked historical cues, so policy contrasts cannot isolate the contribution of dependency inference or reserve behavior. This is a documented prompt/construct confound, not a finding that these specific responses were caused by it. Preserve observed scores; do not retroactively modify labels or prompts.

**Recommended manuscript addition** (Construct validity): “In the archived E05.3 records, this mismatch occurred for 38/144 Independent and 40/144 Dependent verification operations. The difference in prompt presentation prevents attributing downstream changes exclusively to probabilistic dependency inference. The causal impact of the inconsistency was not separately estimated.”

## Claim constraints and submission gate
| Claim or prerequisite | Decision |
|---|---|
| Conditional theoretical advantage of correctly specified dependency-aware VOI | Supported under explicit assumptions |
| General superiority over simple policies | Not supported; retain adverse comparisons and TTL/NoMemory findings |
| Calibrated hazard, learned dependency graph, certified evidence gate, full lifecycle integration | Proposed; current experiments do not validate integrated V5 |
| Real-world cross-domain generalization | Not supported by fictional fixtures; software evidence is specifically executable but selected |
| Robustness to verifier misspecification | Limited to tested constructed models; no arbitrary-distribution safety guarantee |
| Independent reproduction | Not performed. Recalculation from existing records is not independent rerunning or source/environment reconstruction. |
| Full archival release | Existing archives cover earlier source, V5 adapters, logs, selected environment metadata and later scripts. Release still needs E05.1B build and associated patch/source evidence, model digest and exact runtime/environment inventory, provenance of intermediate archives and public version identifier. Some are available as separate user archives, not packaged or verified in E10. |
| Novelty | E09 targeted prior-art check, not exhaustive review or head-to-head experiment against contemporary systems. |
| Author, affiliation, target journal, declarations, code/data availability/access and licensing | Require author confirmation before submission. |

## Next step (E11)
Freeze the E09 empirical tables and figures; use this audit finding to update limitations and the supplementary data-provenance statement; prepare a public reproducibility package with the original source and evidence archives and a README mapping each experiment to its files, then select a journal and finalize manuscript-specific submission materials. Do not repeat E01–E07. A new prospective external benchmark is optional only if the author elects to pursue stronger deployment/generalization claims; it would require an independently frozen protocol and new data, not repetition or post-hoc retuning of these tests.

## Files and execution
- audit_records.py: independent, read-only checker of archives and manuscript tables. Requires Python, pandas, NumPy and Pillow.
- claim_audit.csv: each of the 44 grouped checks, source, scope and pass/fail.
- audit_summary.json: machine-readable result and quantified cue conflict.
- recomputed_Table_01.csv through recomputed_Table_09.csv; recomputed_trajectory_metrics.csv; paired_seed_differences.csv.
- sources/: four evaluation files verified against protocol hashes, supplied as audit dependencies, not called by checker.
- input_manifest.sha256: exact hashes of archived evidence, E09 package, prior source archive and four source files.
- audit_console.txt: execution findings.

Put the evidence ZIP and extracted E09 manuscript directory beside this extracted E10 folder, then run from the parent:
```bash
python VAMP_E10/audit_records.py VAMP_E07_Evidence.zip VAMP_E09 VAMP_E10/sources VAMP_E10/recheck
```
The script reads saved protocol truths, model outputs and logs; saves new derived audit files only. It returns nonzero for a failed check. The archive and manuscript must retain original bytes. SHA-256 establishes byte consistency, not independent experimental validity.
