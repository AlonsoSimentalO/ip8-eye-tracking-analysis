# Core gaze data dictionary

Release: `tgd-core-0.1`. Source layout: Studio 3.4.6, 1,300-byte header, 68-byte little-endian records.

## Sample Parquet files

Each file preserves all native records of one recording in source order. Every numeric column is read back and verified against the original. Native float32 bit patterns are retained, including numeric values under invalid tracking flags; no rounding, cleaning, interpolation, smoothing, or sample deletion is performed.

| Column | Parquet/Arrow type | Meaning |
|---|---|---|
| `recording_id` | string | Exact database RecordingId and native filename UUID. Identifies the recording even when exported names collide. |
| `participant_id` | string | Exact database ParticipantId; several IDs may refer to the same candidate study person. |
| `participant_key` | string | Stable release-local alias for the exact database participant ID. |
| `candidate_person_key` | nullable string | Release-local candidate consolidation of O/Y prefix + first integer in the original tag. Unconfirmed identity rule; null for unmatched tags. |
| `test_id` | string | Exact database TestId. |
| `test_label` | string | Database test label, e.g. `03-Part1-DE`; not a participant name. |
| `session_label` | string | `Part1`, `Part2`, or `1W`, derived from test names. These are software labels; exact visit delays are not established. |
| `test_order_code` | nullable string | Numeric prefix `01`-`06` where present. Not equivalent to visualization style. |
| `database_valid` | boolean | Original Recording.Valid flag. Invalid-flag files are physically separated from primary files. |
| `sample_index` | uint64 | Zero-based source record index; `(recording_id, sample_index)` is the sample key. |
| `recording_time_us` | int64 | Native clock at offset 0: recording-relative microseconds in the validated layout; first sample need not be at zero. |
| `eye_tracker_timestamp_us` | int64 | Native clock at offset 8, equal to exported EyeTrackerTimestamp in validation references. No assumed Unix epoch is applied. |
| `gaze_left_x_mm`, `gaze_left_y_mm` | float32 | Native left gaze X/Y at offsets 16/20, matching export ADCS millimeter fields. |
| `gaze_right_x_mm`, `gaze_right_y_mm` | float32 | Native right gaze X/Y at offsets 24/28. |
| `pupil_left_mm`, `pupil_right_mm` | float32 | Native pupil measurements at offsets 60/64. |
| `validity_left` | uint8 | `(raw_validity_word >> 4) & 15`. |
| `validity_right` | uint8 | `raw_validity_word & 15`. |
| `raw_validity_word` | uint32 | Exact native word at offset 56. Unknown upper bits or unsupported combinations quarantine a recording. |
| `stimulus` | nullable string | Route-movie token such as `P1M.avi`, assigned by database media interval membership. |
| `condition_code` | nullable string | Observed A/M/R movie code. Abstract/mixed/realistic is a contextual interpretation, not an independently verified codebook. |
| `media_interval_id` | nullable string | Exact database MediaSeqId associated with a unique movie interval. |
| `ambiguous_movie_interval` | boolean | More than one route-movie interval contains the sample. In that case the assignment columns are null. |

## Validity and missing values

The validated code scale runs from 0 (high confidence in eye identification) to 4 (eye not found). Code 2 indicates uncertain eye identification; it should not be treated as equivalent to code 0. Observed supported pairs include `(0,0)`, `(0,4)`, `(4,0)`, `(4,4)`, `(1,3)`, `(3,1)`, and `(2,2)`.

Primary float columns deliberately retain original values even under code 4. To reproduce the reference export's missingness for the six implemented gaze/pupil fields, mask an eye's fields where its code is 4. This is an export-availability rule, not an assertion that every code 0-3 sample is scientifically appropriate for every analysis. Any stronger quality policy belongs in a separate analysis layer.

Native NaN/infinite values, if encountered, remain native floating-point values rather than being silently converted to Arrow nulls. Their counts are recorded in the per-recording manifest.

## Geometry and media linkage

`recordings.parquet` stores the exact display dimensions and tracking-plane geometry from the database. The resolution Size payload is parsed through a limited, allowlisted metadata reader; serialized objects are never executed. Tracking-height values are preserved exactly, not rounded to a nominal common height.

`media_intervals.parquet` stores normalized movie boundaries:

```text
start_us = MediaSeq.Start - Recording.Start
stop_us  = MediaSeq.Stop  - Recording.Start
membership: start_us <= recording_time_us < stop_us
```

Samples outside known route-movie intervals remain in the dataset with null stimulus/condition. They can belong to instruction, questionnaire, later-visit, or other recorded tasks. Null assignment does not mean the source gaze is missing. All original interval keys and geometry remain available for audit.

## Participant counts and privacy

An exact database ParticipantId is not necessarily an independent human participant. Use the reported exact-ID and candidate-person counts separately. `candidate_person_key` and cohort codes in `participants.parquet` are provisional reconstructions; obtain the codebook before final participant-level statistics or train/test grouping. Nonstandard tags are left unresolved rather than forced into the expected 81-person study.

The dataset retains pseudonymous research linkage, not anonymous data. No participant names, raw tags, recording names, or device serial numbers are exported. Keep the files and manifest local and controlled.

## Scope exclusions

This release does not include Studio pixel coordinates, derived binocular averages, fixation/saccade classifications, pupil preprocessing, or AOI annotations. Exact Studio pixel rounding had rare one-pixel discrepancies in independent tests. The six unresolved eye-position slots are not reinterpreted as validated fields. Original native files retain all omitted bytes and remain unchanged.
