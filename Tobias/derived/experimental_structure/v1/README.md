# Tobias experimental structure v1

Phase E annotation sidecar, 2026-11-06. See the [full report](../../../reports/phase_e/README.md).

This directory adds metadata-supported intervals; the original [core gaze dataset](../../tgd_core/v1/README.md) remains unchanged.

- `activity_intervals.parquet`: exhaustive, nonoverlapping half-open `[start_us, stop_us)` intervals over each recovered recording's DB duration. Original microsecond coordinates are retained.
- `sample_start_index`, `sample_stop_index_exclusive`: zero-based half-open ranges into the corresponding core Parquet. Their sample counts sum to all 4,711,223 recovered rows. Zero-sample intervals are valid metadata intervals.
- `recording_key` and `participant_key`: exact project-qualified native keys. Match samples by recording key and sample-index range; do not join by clock alone across recordings.
- `activity_code`: exact configured URL mapping only. Null means unclassified, not a known task assigned from neighbors.
- `activity_kind`: visualization, questionnaire_A/B, unclassified web category or unobserved_transition. A questionnaire's condition is context, not environment exposure.
- `condition_code`: RC/RnC/AC/AnC for exact activity mappings. No inferred propagation through gaps or unknown URLs.
- `unobserved_transition`: no observed active web-page interval; can include End instructions or other non-web content. Separate End metadata are in the report directory.
- `candidate_code`, `tag_role`: allowlisted metadata-code normalization retaining project and prefix. Human identity and final inclusion are unconfirmed. PS01 and VS01 are never merged.
- `participant_coverage.csv`: all 55 registered PS/VS native IDs, including eight without recordings, with visualization/questionnaire coverage.
- `candidate_code_coverage.csv`: candidate normalized code groups; `recording_coverage.csv` and `activity_coverage.csv` retain every recovered recording/attempt.
- `configured_activities.csv`, `presentation_sequences.csv`: source configuration mappings without private URLs. Hidden legacy sequences are preserved separately.
- `webpage_visits.csv`: exact source page intervals corroborated by native start/stop events; `media_segments.csv` keeps the underlying rendering splits.
- `manifest.json`, `protocol.json`: hashes, methods, confidence policies and unresolved fields.

The interval sidecar supplies no gaze-quality score, fixation/saccade labels, behavioral accuracy, individual age, camera viewpoint or final study-inclusion flag. It does not filter the core dataset. Prefix-based study/pilot roles are hypotheses supported by stored metadata, not an approved cohort-selection policy.

For a core sample with matching `recording_key`, use `sample_start_index <= sample_index < sample_stop_index_exclusive`. The interval partition guarantees exactly one match. Visualization analyses should additionally select `activity_kind == 'visualization'`; counting questionnaire rows as environment exposure would mix tasks.
