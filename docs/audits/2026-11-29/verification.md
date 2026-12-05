# Consolidation implementation and verification

## Implemented

- Shared the existing participant split, scaled ridge, held-out evaluation
  and participant-weighted error code in
  [evaluation.grouped](../../../code/ip8/evaluation/grouped.py).
  Ismini, Rebecca and the new-metric workflows use the same path. The old
  Ismini helper imports and its recall-specific loss defaults still work.
- Added verified analytical table resolution to
  [the run store](../../../code/ip8/provenance/store.py) and used it in the
  existing prediction consumers. The function verifies completion,
  containment and SHA-256. Study-specific units, linkage and outcomes stay
  in each workflow.
- Added a [declared-output checker](../../../tools/check_release_integrity.py)
  and updated the live guides, research log and
  [scientific release index](../../analysis/README.md). Historical study-local
  scripts, original inputs and all historical releases retain their paths.
- Initialized Git with an unborn local `main` branch and a reviewed
  [allowlist](../../../.gitignore). No files are staged, no commit exists,
  and no remote is configured. See the [storage and Git policy](../../reproducibility/git.md).

## Regression evidence

| Check | Observed result |
| --- | --- |
| Whole suite | 101 tests passed before consolidation and 103 after adding the focused grouped evaluation and release-input tests. The suite includes representative native-sample parity, feature math, model contracts and linkage coverage. Baseline (authorized workspace: `runs/20261129T154450Z_all_repository-checks_9b7dae5d/test_results.json`) · Final suite (authorized workspace: `runs/2026-11-29_repository_consolidation_checks_v1/test_results.json`). |
| Cross-stage numerical regression | Synthetic pre/post evaluation gave exact equality for assignments, 48 paired held-out rows per pathway, clipping, participant errors and bootstrap intervals. The two paths exercised fixed gaze input and a fold-local transformation. The documented synthetic model example separately yielded 16 paired held-out rows and zero MAE gain with a null added predictor. |
| Release preservation | 151 pre-existing top-level run manifests and 8,618 declared artifacts had identical SHA-256 digests before and after. Inventoried 15,294 study, handover and research-office files also retained their paths, sizes and modification times. Cache/dependency directories were outside this size/time inventory. This does not represent a new checksum of every native source. |
| Command and reporting smoke checks | Parsed 175 Python files and exercised help for all 47 commands. The three prediction consumers imported the shared evaluator and five representative configured analytical inputs passed their seals. Study inspection returned the expected counts. The figure-only quality command rendered availability for 371 recordings from an existing quality run. Both wrote separate development outputs. `pip check` reported no broken requirements. Inspection (authorized workspace: `runs/2026-11-29_repository_consolidation_inspect_v1/run.json`) · Figure smoke check (authorized workspace: `runs/2026-11-29_repository_consolidation_render_v1/run.json`). |
| Git visibility | Used Git status, the 225-file candidate list, and positive and negative ignore probes. Only three named run outputs are eligible. Reviewed two raster effect plots and the 28-row aggregate prediction CSV by schema and row contents. No study roots, participant tables, raw exports, manuscript archives, local settings or secrets appeared in the candidate list. Common token and machine path patterns were also checked across text candidates. |
| Reading and links | Validated 106 local references across ten new and revised entry guides, index and consolidation documents. A known obsolete link in an archived speaker script remains recorded in the initial audit. |

No study recovery, outcome scoring, study-data model fit or scientific
feature extraction was run as part of this consolidation. Validation
establishes local integrity and regression parity for the tested paths.
Clean installation and full independent replay on another machine
remain open. Initial audit (authorized workspace: `docs/audits/2026-11-26/README.md`) ·
[Updated audit and remaining priorities](README.md).
