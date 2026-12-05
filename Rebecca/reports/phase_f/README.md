# F. Data quality assessment and descriptive EDA

All 59 recordings and 7,058,052 samples were assessed one selected-column recording at a time. No original or core row was modified. All 60 behavioural participants remain in behavioural summaries. No inferential tests or model training were performed.

## Definitions

Primary available gaze requires at least one validity0 eye with finite X/Y. Binocular and eye-specific availability are separate. Sensitivity views use codes 0/1 or codes<4. On-display bounds use continuous x=X/tracking_width and y=1-Y/tracking_height, without pixel rounding or clipping. These are display bounds, not video content/AOIs. Pupils require eye code 0, finite diameter>0; no light, position, baseline or age correction is applied. Native raw values remain preserved regardless of these analytic masks.

Consecutive unavailable runs are source validity episodes, not detected blinks. Inter-eye separation in display pixels is a diagnostic, not calibration accuracy. Pooled quantiles use fixed histogram bins with explicit under/overflow; individual-recording quantiles are exact. Source A/B groups are between people; the four routes/tasks are repeated within people. Dots in outcome figures represent person/route summaries, not independent raw samples.

## Observed coverage

| Scope | Activity | Sample rows | Any-code 0 % | Both-code 0 % | Any-code 0 on-display % |
|---|---|---:|---:|---:|---:|
| all | ALL | 7,058,052 | 82.22 | 78.41 | 81.31 |
| all | route_video | 3,310,598 | 85.57 | 82.15 | 85.01 |
| condition_A | ALL | 3,525,964 | 76.24 | 72.44 | 75.46 |
| condition_A | route_video | 1,683,164 | 80.14 | 76.69 | 79.66 |
| condition_B | ALL | 3,532,088 | 88.18 | 84.36 | 87.16 |
| condition_B | route_video | 1,627,434 | 91.18 | 87.79 | 90.55 |

These are sample-weighted descriptive percentages. The difference between source groups cannot be interpreted as a causal height effect. Tracking quality varies substantially between people:full-record primary availability1.56-98.88%, median 91.53%. The worst case RE-S006/RE-R019 contains 97.47% validity(4,4) rows despite perfect decoder/reference and byte-preservation checks. It is retained for a future declared quality policy.

All-record sensitivity availability is 83.68% for codes 0/1 and 84.93% for codes<4; video values are 86.50% and 87.67%. Therefore strict code 0 unavailability is not identical to export missingness. Both clocks are strictly increasing with no intersample interval>25 ms. Tracker effective frequency is about 60.009 Hz; the recording-relative clock has a different rate. Native files confirm the stored cadence, so the 60 Hz observation cannot be attributed solely to this TSV export. The thesis describes TX300 hardware capable of 300 Hz; the native tracker-name field is empty, and the acquisition-setting history remains unavailable.

An additional check reproduces all 59 stored GazeQuality and all 59 DataQuality integers. Rounded non-(4,4) percentages match GazeQuality. Rounded mean per-eye reliability, 100*mean((8-validityLeft-validityRight)/8), matches DataQuality for the observed flag combinations. This is empirical corroboration of aggregate native validity accounting, not an accuracy estimate or a new eye-validity rule. [Native check table](native_quality_corroboration.csv).

## Behavioural exploration

There are 240 person/route rows, with 16 recognition and 8 JRD trials per row. All source solution keys resolve. Recognition has 7 explicit timeouts; both answered-trial accuracy and all-trial accuracy are stored with denominators. JRD uses shortest circular angular error from the verified seven-position key. No published below-chance exclusions, hit-rate gates, manual reaction-time deletion, median splits or outlier removal are adopted. Sequence permutation checks are available; sequence error and VSM scores remain unassigned.

## Figures

- [01 validity by participant](figures/01_validity_by_participant.png) ([SVG](figures/01_validity_by_participant.svg), [PDF](figures/01_validity_by_participant.pdf)).
- [02 availability through time](figures/02_availability_through_time.png) ([SVG](figures/02_availability_through_time.svg), [PDF](figures/02_availability_through_time.pdf)).
- [03 quality by task route condition](figures/03_quality_by_task_route_condition.png) ([SVG](figures/03_quality_by_task_route_condition.svg), [PDF](figures/03_quality_by_task_route_condition.pdf)).
- [04 video screen occupancy](figures/04_video_screen_occupancy.png) ([SVG](figures/04_video_screen_occupancy.svg), [PDF](figures/04_video_screen_occupancy.pdf)).
- [05 pupil and binocular diagnostics](figures/05_pupil_and_binocular_diagnostics.png) ([SVG](figures/05_pupil_and_binocular_diagnostics.svg), [PDF](figures/05_pupil_and_binocular_diagnostics.pdf)).
- [06 native sampling clocks](figures/06_native_sampling_clocks.png) ([SVG](figures/06_native_sampling_clocks.svg), [PDF](figures/06_native_sampling_clocks.pdf)).
- [07 behavioural outcomes](figures/07_behavioural_outcomes.png) ([SVG](figures/07_behavioural_outcomes.svg), [PDF](figures/07_behavioural_outcomes.pdf)).
- [08 cohort questionnaire coverage](figures/08_cohort_questionnaire_coverage.png) ([SVG](figures/08_cohort_questionnaire_coverage.svg), [PDF](figures/08_cohort_questionnaire_coverage.pdf)).
- [09 native quality corroboration](figures/09_native_quality_corroboration.png) ([SVG](figures/09_native_quality_corroboration.svg), [PDF](figures/09_native_quality_corroboration.pdf)).

## Actual results and reproduction

[Recording quality](../../derived/quality_eda/v1/recording_quality.csv), [person/task/route quality](../../derived/quality_eda/v1/recording_task_route_quality.csv), [pooled metrics](../../derived/quality_eda/v1/pooled_quality.csv), [5s bins](../../derived/quality_eda/v1/time_bins_5s.csv), [person/route behavioural outcomes](../../derived/quality_eda/v1/behaviour_person_route.csv), [interval quality](../../derived/quality_eda/v1/interval_quality.parquet).

[Script](../../scripts/quality.py), [declared metric protocol](../../derived/quality_eda/v1/protocol.json), [summary](summary.json), [manifest](../../derived/quality_eda/v1/manifest.json). The mathematical mask, distribution and run functions are reused unchanged from Tobias. Rebecca-specific code changes the sources, source-code linkage, actual scene partitions and between-person condition/within-person route grouping.
