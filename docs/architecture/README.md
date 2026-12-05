# Operational architecture

`ip8` is installed from `code/`. Use the existing package and its
study configurations for new work. The arrows describe dependencies,
including how a model can start from a frozen analytical table.

```mermaid
flowchart TD
    A["A. Native recordings, exports, surveys, and study sources"]
    B["B. Verified study release and experimental linkage"]
    C["C. Configured analytical episode, AOI, or trial ledger"]
    D["D. Validated feature pools and eligibility views"]
    E["E. Study-specific associations and grouped prediction"]
    F["F. Scientific tables, figures, and verification"]
    A --> B --> C --> D --> E --> F
```

| Stage | Shared responsibility | Study-specific responsibility |
| --- | --- | --- |
| A. Source | `io` streams exports and opens SQLite read-only; `decoders` supports tested Studio 3.4.6/3.4.8 layouts; `surveys` preserves validated member bytes and response provenance. | Acquisition format, source permissions, auxiliary evidence and recording/project identity. |
| B. Study release | `schemas`, `validation`, `studies.release.Study` and `experiments` provide recordings, sidecar-based intervals, quality references and provenance. | Ismini phases and candidate identity, Tobias PS/VS and attempts, Rebecca EVE identities, routes, trials and A/B source codes. Historic reconstruction of experimental evidence remains in study-local recipes. |
| C. Analytical access | Named config paths and `provenance.store.sealed_file` provide read-only access with release status and hash checks. | Consumer names the study, unit, stable keys, covariates, measurement/policy fields and its outcome. Ismini uses media interval IDs; Rebecca uses segment/route/trial keys and separately verified joins. See [table and join contracts](models.md). |
| D. Features | `preprocessing`, `quality` and `features` provide time weighting, gaze projection, spatial measures and event/polygon utilities. | Sampling, clock-gap and geometry assumptions, event source, visibility, coverage and admission. [Metric contracts](../analysis/metrics.md). |
| E. Analysis | `models.statistical` provides association utilities; `evaluation.grouped` provides seeded participant splits, matched ridge fits and participant-level errors. | `analysis` keeps endpoints, models, design matrices, sensitivity families, units, eligibility and reporting scope explicit. [Release index](../analysis/README.md). |
| F. Reporting | `visualization` renders figures, `provenance` hashes outputs and `validation` provides independent checks where available. | Captions, uncertainty families, eligibility descriptions, evidence scope and interpretation. Some commands generate figures alongside estimates; other figures can be produced from frozen tables. |

## Contracts and execution boundaries

- Native values, missingness reasons, quality masks and eligibility are
  separate fields. Decoding preserves values and does not apply analytical
  policy. Stage-specific cohorts are explicitly documented.
- The common layer is an access and provenance convention over study-specific
  tables. It keeps aliases separate from native IDs, uses explicit keys and
  preserves task/outcome meaning. A normalized screen unit alone does not make
  designs or measurements comparable across studies.
- `configs/studies/` contains declared study conventions and pinned analytical
  release paths. `configs/tools.local.json` is for local tools. Scripts should
  avoid embedding host paths or importing historical scripts.
- Workflows enter through `python -m ip8` and new runs write under `runs/`.
  The survey handover uses an explicit, non-overwriting source-copy destination.
  Compare outputs with their manifests before using a release. Failed attempts
  remain provenance. Choose a release by scientific status, not suffix alone.
- Study trees retain their historical scripts and referenced source files.
  Recovery and data-dependent verifiers need the authorized workspace.
  See [reproduction](../reproducibility/README.md) for stage-specific examples.
