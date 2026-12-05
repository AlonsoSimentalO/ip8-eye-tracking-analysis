# Dataset delivery and access

The three reconstructed datasets are real, participant-level Parquet
releases. The [release inventory](release_inventory.csv) identifies the exact
directory and volume of each one. This Git repository delivers analysis code,
dataset schemas, documentation, and [aggregate evidence](../analysis/README.md).
The authorized private checkout also includes a data delivery. Hydrate the
large files and restore the packaged Rebecca export following
[the checkout instructions](../../data_delivery/README.md).

## Data handover for authorized readers

The paths below are relative to the full IP8 workspace. Provide the frozen
directories through the approved research storage or handover channel and
retain the relative paths expected by the study configurations. In the
authorized checkout, Git LFS populates those paths.

| Study | Recovered recordings | Experimental and behavioral layer |
| --- | --- | --- |
| [Ismini](../evidence/ismini.md) | `Ismini/derived/tgd_core/v0.1/` contains `manifest.json`, `samples/`, `invalid_recovered/` and `media_intervals.parquet`. | The complete linked learning table is `runs/2026-11-22_ismini_rq3_phases1_2_v2/learning_episodes.parquet`. The same run provides `aoi_dwell.parquet`. It links the gaze views to the supplied immediate recall and ability outcomes. |
| [Rebecca](../evidence/rebecca.md) | `Rebecca/derived/tgd_core/v1/` contains the core manifest and `samples/`. `Rebecca/derived/experimental_structure/v1/activity_intervals.parquet` supplies experimental intervals. | `runs/2026-11-22_rebecca_rq3_phases1_2_v1/route_features.parquet` is the linked JRD feature input. Later feature and recognition inputs are pinned in [the Stage B config](../../configs/studies/gaze_metrics_stage_b.json). |
| [Tobias](../evidence/tobias.md) | `Tobias/derived/tgd_core/v1/` contains the core manifest and `samples/`. `Tobias/derived/experimental_structure/v1/activity_intervals.parquet` supplies PS and VS intervals. | Study-specific condition, questionnaire linkage and quality outputs are in the Tobias tree. Verified objective performance scores for VS remain a dependency. |

Include each required run's original `run.json`, declared input tables and
lineage when assembling a data handover. Preserve the Ismini invalid audit
separately. For the full reproduction chain, use the
[configuration directory](../../configs/studies), [analysis index](../analysis/README.md)
and [reproduction guide](../reproducibility/README.md). Native exports,
individual survey responses, gaze/behavior ledgers and trial rows are
access-controlled. The data location is established with the project owner.

## Core Parquet schema

The recordings store one row per native sample. Fields common to the
three observed releases include:

| Fields | Type and meaning |
| --- | --- |
| `recording_id`, `participant_id`, `participant_key`, `test_id`, `test_label` | Strings for source linkage. Join using the study adapter and project or registration context where required. |
| `database_valid` | Boolean database disposition, distinct from per-eye validity and analytical eligibility. |
| `sample_index` | Unsigned 64-bit native row index. |
| `recording_time_us`, `eye_tracker_timestamp_us` | Signed 64-bit timestamps in microseconds. The recording relative and tracker origins differ. |
| `gaze_left_x_mm`, `gaze_left_y_mm`, `gaze_right_x_mm`, `gaze_right_y_mm` | Float32 per-eye gaze coordinates in millimeters. Use study projection rules for pixel or normalized features. |
| `pupil_left_mm`, `pupil_right_mm` | Float32 per-eye pupil diameter in millimeters. |
| `validity_left`, `validity_right`, `raw_validity_word` | Unsigned 8-bit eye validity codes and 32-bit native word. Native measurements remain stored under invalid codes. |

Ismini's historical release also stores session, test order, stimulus and
interval linkage. The Rebecca and Tobias releases include project and
recording aliases, the 24 unmapped native bytes and the event-monitor
word. Fixation metrics, AOI dwell, pupil summaries and outcome scores live
in separate analytical releases. Rows and identifiers from those releases
are outside the shareable aggregate evidence.
