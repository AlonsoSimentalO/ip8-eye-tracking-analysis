# Rebecca recovered data dictionary

## Core samples

One file per recording under`derived/tgd_core/v1/samples/RE/`. [Manifest](derived/tgd_core/v1/manifest.json) gives exact source/output hashes, counts, geometry, raw validity frequencies and clock bounds. The native reader is version-gated to Studio 3.4.8 and frozen by SHA-256.

| Column | Arrow type | Meaning |
|---|---|---|
| project | string | Exact source/native linkage or stable pseudonymous alias |
| recording_key | string | Exact source/native linkage or stable pseudonymous alias |
| participant_key | string | Exact source/native linkage or stable pseudonymous alias |
| recording_id | string | Exact source/native linkage or stable pseudonymous alias |
| participant_id | string | Exact source/native linkage or stable pseudonymous alias |
| recording_alias | string | Exact source/native linkage or stable pseudonymous alias |
| participant_alias | string | Exact source/native linkage or stable pseudonymous alias |
| test_id | string | Exact source/native linkage or stable pseudonymous alias |
| test_label | string | Exact source/native linkage or stable pseudonymous alias |
| database_valid | bool | Original Tobii Valid flag; not an eye-tracking quality inclusion rule |
| sample_index | uint64 | Derived zero-based index within recording; TSV GazePointIndex=index+1 |
| recording_time_us | int64 | Native recording-relative microseconds, int64; exported ms are rounded |
| eye_tracker_timestamp_us | int64 | Native tracker-clock microseconds, int64; do not assume host UTC |
| gaze_left_x_mm | float | Original per-eye ADCSmm; float32, unmasked, unrounded |
| gaze_left_y_mm | float | Original per-eye ADCSmm; float32, unmasked, unrounded |
| gaze_right_x_mm | float | Original per-eye ADCSmm; float32, unmasked, unrounded |
| gaze_right_y_mm | float | Original per-eye ADCSmm; float32, unmasked, unrounded |
| pupil_left_mm | float | Original pupil diameter mm; raw float32 |
| pupil_right_mm | float | Original pupil diameter mm; raw float32 |
| validity_left | uint8 | Unmodified left validity nibble, 0..4 |
| validity_right | uint8 | Unmodified right validity nibble, 0..4 |
| raw_validity_word | uint32 | Native uint32:bits4-7 left, bits0-3 right; upper bits zero in this cohort |
| native_unmapped_bytes_32_55 | fixed_size_binary[24] | All 24 uninterpreted native bytes, losslessly preserved |
| eventmonitor_word | uint32 | Original companion uint32; semantics unresolved |

No column is nulled to mimic an export. Invalid/uncertain native measurements, including numeric zeros, are retained. Use explicit validity masks for analysis. Code0 is the strict primary policy; 0/1 and<4 are separate sensitivity policies, not new native values. The seven observed left/right pairs are(0,0),(0,4),(4,0),(4,4),(1,3),(3,1),(2,2).

Native record offsets:clocks0/8, leftXY16/20, rightXY24/28, opaque bytes32-55, validity word56, pupils60/64, total 68 bytes. Companion280-byte header plus 12-byte rows stores the same relative clock and a uint32 word. The 1300-byte TGD and 280-byte companion headers are saved under`derived/tgd_core/v1/headers/RE/` for exact provenance. Headers are source metadata and are not anonymized analytical tables.

Display geometry is 1920x1080px, tracking plane513.7999877929688x289.94415283203125 mm for all 59 recordings. Continuous normalized display coordinates arex=X/width_mm andy=1-Y/height_mm. These use the native bottom-origin millimetre geometry corroborated by exported pixels. Exact Studio pixel reproduction has rare1px residuals, so the core deliberately preserves native mm instead of substituting rounded pixels.

## Joins and experimental sidecars

- `recording_key=RE:<native RecordingId>` and`participant_key=RE:<native ParticipantId>` prevent cross-study UUID ambiguity.
- [recording_coverage.csv](derived/experimental_structure/v1/recording_coverage.csv) joins native keys/aliases to study_alias, source code, EVE session, source condition and route order.
- [participants.csv](derived/experimental_structure/v1/participants.csv) has 60 source study codes, including the person without gaze, age, sex, SBSOD, gaming categories, registration/version counts and explicit mapping evidence. Study aliases RE-Sxxx, native aliases RE-Pxxx and recording aliases RE-Rxxx are distinct namespaces.
- [activity_intervals.parquet](derived/experimental_structure/v1/activity_intervals.parquet) partitions each recording by`[sample_start_index, sample_stop_index_exclusive)`. `start_us/stop_us` are native relative-time boundaries mapped from EVE logs; endpoints are half-open. Every sample is assigned once, including explicit unassigned gaps.
- [scene_intervals.parquet](derived/experimental_structure/v1/scene_intervals.parquet) preserves all 60 participants' observed scenes, source start/end row IDs, local-wall times and separate block_number/actual route_number. The root scene is a container, not a competing leaf activity.
- [behavioural_trials.parquet](derived/experimental_structure/v1/behavioural_trials.parquet) preserves source response values, trial descriptors, source row IDs, recognition RTms and compatible recognition/JRD scores. Unavailable sequence scores remain null. `Recall` is the source label for landmark recognition.
- [behaviour_gaze_linkage.parquet](derived/experimental_structure/v1/behaviour_gaze_linkage.parquet) maps response-log times to first following native sample indices. These markers include application latency and are not gaze events/stimulus onsets.
- [vsm_responses.csv](derived/experimental_structure/v1/vsm_responses.csv) retains all 61 response versions; blank answers are null and scores unresolved. [questionnaire_versions.csv](derived/experimental_structure/v1/questionnaire_versions.csv) retains repeated selected-question responses and the last-inserted selection flag.
- Source A/B are between-person labels. Task-scene B1..B4 denote blocks. Do not interpret those scene suffixes as height-condition assignments.

## Clock warning and permitted descriptive use

Recording.Start/EventData.TimeStamp share a native device clock. CreationDate and EVE time strings are host-local calendar values. Tracker timestamps form another clock. Local-wall integer microseconds are a convenient calendar encoding, not a UTC claim. Independent CreationDate, TSV and key checks establish the current bridges; do not concatenate raw clocks across studies as if synchronized.

Gaze is ready for declared descriptive analyses at recording, person, route and scene/task level. Core recovery does not establish fixation labels, calibration accuracy, video-frame/building AOIs, light-corrected pupil effects, or appropriate participant exclusions. See [quality definitions](reports/phase_f/README.md) and [open issues](reports/open_issues.csv).
