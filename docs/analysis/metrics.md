# Gaze measurement reference

Time weighting uses observed duration in the declared interval with
study-configured handling of native clock gaps and projection. Null denotes
unavailable or unsupported measurement. A valid zero is retained when the
feature definition permits it.

| Metric | Definition and unit | Scope and interpretation |
| --- | --- | --- |
| Global RMS Spatial Dispersion | Square root of the observed-time-weighted mean squared Euclidean distance from the weighted gaze centroid, using normalized screen coordinates. | Ismini and Rebecca. Overall spread depends on the display geometry, task and supported gaze, independently of where the centroid sits. |
| Normalized Grid Entropy | Shannon entropy of observed-time occupancy across a fixed 4 × 4 screen grid, divided by log₂(16), leaving entropy between 0 and 1. | Ismini and Rebecca. Measures occupancy in this grid. Grid size and binning affect the measure. |
| Temporal RMS Change | Mean within-bin RMS of bins 8–10 minus mean within-bin RMS of bins 1–3, across ten equal-duration episode bins. Same spatial units as Global RMS. | Ismini and Rebecca. Requires support in the selected bins. Stimulus changes over the episode can contribute. |
| Mean Fixation Duration | Arithmetic mean duration, in ms, of the qualifying complete fixation events for the episode. | Ismini uses an approximately validated native detector aggregate. Historical references span seven Older–Mixed people, with five reserved for validation. Rebecca uses verified route-local historical Tobii I-VT event labels. The two realizations have different event provenance. |
| Semantic AOI Dwell | Supported observed time intersecting an active polygon divided by supported observed time during that AOI's visibility. Fraction or percentage with explicit scaling. | Ismini Mixed polygons and stipulated local support. Realistic uses transferred geometry and separate sensitivity checks. Overlapping AOIs can share time. Relative allocation uses co-visible masks partitioned into mutually exclusive time states. |
| Pupil Diameter | Time-weighted median diameter in mm. Fuse positive, finite supported per-eye measurements by averaging both when both pass. | Ismini and Rebecca. Eye and missed-signal sensitivity are documented. Brightness is a proxy in Ismini. There is no matched pre-stimulus baseline, and Rebecca lacks equivalent footage-based controls. |
| Centroid Saccade Amplitude | Angle in degrees between rays from the same verified eye position to successive fixation centroids in each accepted historical event triplet, aggregated by route median. | Rebecca only for the full analytical cohort. The contracted geometry estimates angular inter-fixation displacement. Ismini's reference event angles can be reproduced, but native event-triplet recall and precision failed admission. |
| K coefficient | Standardized departing-fixation duration minus standardized ensuing centroid amplitude, aggregated from historical pairs across supported relative-time bins. Unitless. | Rebecca exploratory. See recorded pair/bin criteria and the fold-specific reference scales for prediction. Ismini retains a restricted export pilot. |

## Quality policies and use

Ismini's standard global view uses Strict code 0 with 80% whole-episode
support and 50% in each of ten bins. Flexible uses codes 0+1, 50% overall
and 30% in every bin. Codes concern the tracker’s per-eye association
status. Coverage measures time support. Temporal RMS has extra support
requirements, and event completeness and AOI visibility use their own
admission rules. Rebecca evaluates the inherited policies on its own route
coverage and uses Strict as primary with a limited Flexible sensitivity.
Use the exact eligibility field and version attached to the relevant table.
Native clock cadence is approximately 300 Hz in Ismini and 60 Hz in the
Rebecca and Tobias recovered recordings. No blanket resampling establishes
metric or scientific comparability.

[Quality policy](ismini_rq1_phase4.md) · [Rebecca quality audit](rebecca_rq3_quality_decision.md) ·
[Spatial resolution checks](ismini_rq1_phase3.md) · [Temporal implementation](ismini_rq1_phase5_temporal.md) ·
[Fixation validation](ismini_rq1_phase5_v3.md) · [AOI method](ismini_aoi_phase4.md) ·
[Stage A measurement contracts](gaze_metrics_stage_a.md).
