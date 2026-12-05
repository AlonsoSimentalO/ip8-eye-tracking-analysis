# Scientific evidence and analysis entry points

The study summaries link to figures and aggregate tables included in this
repository. Each file under runs/ is selected from a named release. The
[artifact catalog](../evidence/artifact_index.csv) records exact paths and
SHA-256 digests. The [data guide](../data/README.md) locates the full releases
and inputs for authorized reproduction.

| Scope | Evidence | Configuration |
| --- | --- | --- |
| Ismini RQ1, RQ2 and RQ3 | [Ismini report](../evidence/ismini.md), including age and rendering, shared ability and recall, prediction, and stimulus-aligned analyses. | [RQ1](../../configs/studies/ismini_rq1_phase5.json), [RQ2](../../configs/studies/ismini_rq2.json), [RQ3](../../configs/studies/ismini_rq3_phase3.json), [prediction](../../configs/studies/ismini_rq3_phase4.json). |
| Rebecca JRD and scene recognition | [Rebecca report](../evidence/rebecca.md), including age adjustment and trial-level discrimination. | [JRD](../../configs/studies/rebecca_rq3_phase3.json), [age](../../configs/studies/rebecca_rq3_age.json), [recognition](../../configs/studies/rebecca_rq3_recognition.json), [prediction](../../configs/studies/rebecca_rq3_phase4.json). |
| Pupil and event metrics | [Admission and results](../evidence/measurements.md), including verified scope by study and association and prediction. | [Validation](../../configs/studies/gaze_metrics_stage_a.json), [analysis](../../configs/studies/gaze_metrics_stage_b.json), [stimulus-locked analysis](../../configs/studies/gaze_followup.json). |
| Tobias | [Recovery, quality and outcome readiness](../evidence/tobias.md). | [Study configuration](../../configs/studies/tobias.json). |

[Metric definitions](metrics.md) · [EDA figures](../evidence/eda.md) · [Models and evaluation](../architecture/models.md) ·
[Project history](../evidence/history.md) · [Verification scope](../evidence/validation.md).
