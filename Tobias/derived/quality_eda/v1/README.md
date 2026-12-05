# Tobias quality and exploratory summaries v1

Phase F, 2026-11-06. All 48 supported recordings and 4,711,223 samples were assessed without modifying core gaze or interval metadata. See the [report](../../../reports/phase_f/README.md) and [methods](../../../reports/phase_f/methods.md).

- `recording_quality.csv`: 48 recording summaries, exact per-recording measurement quantiles, timing/runs and visualization availability.
- `recording_activity_condition_quality.csv`: disjoint per-recording activity-kind/condition groups; counts sum to recording totals. Exact group quantiles; run masks do not bridge other observed categories.
- `candidate_condition_quality.csv`: 33 structurally complete candidate attempts x four visualization conditions. This is a reporting view, not a final inclusion/exclusion policy.
- `native_participant_quality.csv`: 47 project-qualified native identity totals, pooling their recordings. Human identity merging is not asserted.
- `interval_quality.parquet`: all 7,206 Phase E intervals, with additive counts, including zero-sample intervals.
- `pooled_quality.csv`: nested sample-weighted scopes; do not sum all rows. `scope`, `activity_kind`, `condition_code` identify the summary. `ALL` explicitly denotes aggregation, while `unassigned` retains an unknown condition.
- `measurement_histograms.npz`: pooled numeric distributions indexed by group_id and variable; `edges__*` define bins. Tail counts and exact extrema are in pooled tables. Pooled quantiles are binned, not exact sample quantiles.
- `spatial_histograms.npz`: 50x80 on-display fused-point counts per pooled group_id. These are sample-weighted screen distributions, not fixations or 3D AOIs.
- `timestamp_interval_histograms.json`: exact within-recording interval frequency counts for both clocks, in native microseconds.
- `unavailable_run_durations.npz`: whole-recording no-code0 run spans for aggregate diagnostics; not blink classifications.
- `time_bins_5s.csv`: aggregate availability counts per observed five-second bin, not individual gaze rows.
- `protocol.json`, `manifest.json`: definitions, source hashes, output hashes and guards.

Primary availability requires code 0 and finite XY in at least one eye. On-display availability adds independent eye bounds. Positive code-0 pupil values are summarized per eye. All percentages use the documented denominator, not an assumed number of samples at nominal Hz. Unknown activities and all partial/pilot/unclassified records remain represented. No original values, masks, filters, smoothed traces, baseline-corrected pupils or inferred eye events replace source data.
