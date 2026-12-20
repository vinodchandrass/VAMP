# VAMP — E09 substantive manuscript revision

**Status:** revised scientific working draft, not submission-ready.  
**Date:** 19 December 2026.  
**Source:** E08 working manuscript archive. No existing experiment was rerun; no empirical data table or PNG was modified.

## Completed revisions

1. Narrowed thesis to decision-conditioned, uncertain dependency-aware memory revalidation; defined three research questions and separated conceptual, theoretical and empirical claims.
2. Expanded the bibliography from 13 to 20 entries, adding seven established papers: MemGPT, Mem0, Zep, informational substitutes, noisy Bayesian active learning, decision-region active learning and baseline bootstrapping. Verified metadata through arXiv, PMLR, ACL Anthology, journal/index pages, and the archived Nakayashiki v3 PDF. This was a targeted metadata and abstract check, not a full-text systematic novelty audit.
3. Replaced ambiguous validity notation with Z=valid and X=invalid; probability p denotes invalidity in the revised manuscript. Made cold-start priors, conditional event shocks, shared drift, observation likelihoods, confirmation timestamps and lifecycle actions explicit. Hierarchical hazard estimation and lifecycle extensions remain proposed.
4. Made the cost-adjusted dependency threshold explicit, including its restricted assumptions. Included the forecast-versus-decision counterexample and explained the limits of the total variation relative-advantage condition.
5. Reconciled E01.4A directly from the archived source, rather than confusing its parameters with the earlier illustrative instance: prior invalidity 0.1, invalid-reuse loss 100, perfect repair cost 30, symmetric verifier accuracy 0.8, unit check cost. Risks are 10, 9.8, 6.6; two-check net value is 1.4. No experiment rerun was necessary.
6. Expanded methods with exact LLM evaluation sample sizes, cost weights, probe/option restrictions, deterministic oracle scope and experimental variant distinctions. Distinguished Gated (E05.2 presentation gate), VAMP-EG (predictive gate), and VAMP (E05.3 heuristic).
7. Preserved unfavorable comparisons and identified a source-level E05.3 caveat: zero estimated invalidity for a checked key can appear next to its pre-check historical value under Independent and Dependent. NoUpdate jointly disables confirmation-time and content updates. The VAMP vs Dependent comparison is not an isolated mechanism contrast.
8. Explained why six paired environmental seeds cannot produce Holm-adjusted significance over eight comparisons at the 5% level: two-sided exact sign-flip minimum p = 0.03125 vs 0.00625 first Holm threshold.
9. Added two explanatory tables (prior-art positioning and design crosswalk), retaining nine archived empirical tables and all seven original approximately 600-dpi figures. Revised supplement with source reconciliation, identification restrictions, scope crosswalk and descriptive effect sizes.

## Findings retained without alteration

- E01.2: 29.71% lower loss at maximal correlation with correct dependence; harm when dependence is misspecified under independence.
- E02: dependence helps especially under correlated drift; independent methods remain competitive outside correlation regimes.
- E04.3R: fixed and adaptive dependent variants tied on 40/40 new-version choices and 16 checks, but option eligibility differs across policies.
- E05.1C: dependent is better than independent in aggregate loss, but worse than NoMemory and Random.
- E05.2: Gated's loss 1182 is almost the same as Random's 1183; stale choices exceed Independent's.
- E05.3: VAMP loss 2293 vs Independent 2380, TTL 1922, and higher-resource AlwaysVerify 757. No significant contrast after Holm correction. The six-seed comparison is low resolution, not evidence of equivalence.

## Reference verification scope

The seven additions were checked against arXiv 2310.08560, 2504.19413, 2501.13956, 1703.08636 and 1010.3091, and PMLR 33 (Javdani et al.) and 97 (Laroche et al.). The directly overlapping recent research was checked against DOI 10.3390/digital6040095, the supplied 2608.25553v3 PDF, arXiv 2605.06527 and 2609.03340v2, and ACL identifiers 2026.emnlp-main.423, 2026.emnlp-main.260 and 2026.findings-aacl.140. Classical references were checked by title/author and published bibliographic records. The assembled bibliography is not an exhaustive prior-art review. No citation supports comparative superiority against a system not benchmarked.

## Remaining submission decisions

- Confirm author details, affiliation, authorship order, target journal, declaration requirements, and data/code release location.
- Final independent claim-to-record audit and artifact-release manifest, using the existing E07 archive without rerunning completed experiments. The archive is a separate dependency; it is not duplicated here.
- Decide whether the paper will remain a conditional methodological/controlled-evidence article, or whether a separate, genuinely new prospective benchmark against contemporary memory policies and realistic workloads is necessary. A broad deployment-superiority claim is unsupported by the current data.
- Apply journal-specific formatting only after target selection. No architecture score or self-awarded publication-quality rating is asserted.

## Verification performed in E09

The original E08 figure and table files were hash-compared with the revised package. All matched exactly; all seven PNGs retained approximately 600 dpi. Both LaTeX sources compiled; the final PDFs were visually checked at page level. Compilation logs were inspected for unresolved references and overfull boxes. These are artifact checks, not replication of the experimental results.
