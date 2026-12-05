# Tobias recovered core gaze dataset, v1

Completed 2026-11-06: **48 recordings, 4,711,223 samples**. This is the recovered sample-level dataset, not a feasibility report. See the [Phase D report](../../../reports/phase_d/README.md) for evidence and exceptions.

| Source | Recordings | Samples | Recorded native participant IDs |
|---|---:|---:|---:|
| PS | 9 | 284,386 | 9 |
| VS | 39 | 4,426,837 | 38 |

The 47 project-qualified native identities are not a confirmed count of distinct study people. Project PS/VS identity linkage and final-study inclusion remain unresolved.

## Files

- `samples/PS/*.parquet`, `samples/VS/*.parquet`: one file per recording. `project` is also an explicit column; directory names are not Hive partitions.
- [recordings.csv](recordings.csv): one row per converted recording with geometry, DB duration/version, test/presentation-order linkage and output hash.
- [manifest.json](manifest.json): detailed recording integrity, full byte-roundtrip proofs and input/output SHA-256 fingerprints.
- [protocol.json](protocol.json), [schema.json](schema.json): conversion rules, frozen-reader hash, software versions and exact typed columns.
- `headers/PS/`, `headers/VS/`: original 1,300-byte TGD and 280-byte eventmonitor headers for byte reconstruction. These raw metadata are not anonymized exports.
- [quarantine/exception_manifest.json](quarantine/exception_manifest.json): three unlinked PS pairs (36,457 samples) and one unsupported Studio 3.4.1 pair (1,690 header records). Source files were not moved.

## Column interpretation

| Columns | Type / interpretation |
|---|---|
| `project`, `recording_key`, `participant_key` | Strings; keys include project plus native UUID to prevent cross-project collisions |
| `recording_id`, `participant_id`, `recording_alias`, `participant_alias`, `test_id`, `test_label` | Native linkage and pseudonymous aliases; no names or tags |
| `database_valid` | Original DB validity flag, not an independently established gaze-quality label |
| `sample_index` | uint64, zero-based contiguous native record index within a recording |
| `recording_time_us` | int64, original native recording-relative microseconds; first sample need not be zero |
| `eye_tracker_timestamp_us` | int64, original tracker clock; no imposed resynchronization with the other clock |
| `gaze_left_x_mm`, `gaze_left_y_mm`, `gaze_right_x_mm`, `gaze_right_y_mm` | Original float32 ADCS millimeter coordinates |
| `pupil_left_mm`, `pupil_right_mm` | Original float32 pupil measurements in millimeters |
| `validity_left`, `validity_right`, `raw_validity_word` | uint8 eye codes and original uint32 packed flag word |
| `native_unmapped_bytes_32_55` | Fixed binary(24), opaque original bytes; no field semantics assigned |
| `eventmonitor_word` | Original companion uint32 word; no event semantics assigned |

All 24 columns are non-nullable. **Raw invalid-eye measurements were retained**, so non-null gaze/pupil values do not mean usable gaze. No rows were removed, masked, rounded, interpolated or downsampled. Sample-level condition/session labels and derived events are not assigned. Native sample precision and every payload byte are preserved; source headers are retained separately.

## Bounded reading

From `Tobias/`, with the existing project PyArrow dependency available:

```python
import sys
sys.path.insert(0, '../Ismini/.deps/tgd_core_py310')
import pyarrow.dataset as ds

data = ds.dataset('derived/tgd_core/v1/samples', format='parquet')
scanner = data.scanner(
    columns=['recording_key', 'sample_index', 'recording_time_us',
             'gaze_left_x_mm', 'gaze_left_y_mm', 'validity_left'],
    filter=ds.field('project') == 'VS',
    batch_size=65536,
)
for batch in scanner.to_batches():
    # Consume bounded batches; do not assume all values represent valid gaze.
    pass
```

PS semantic fields were validated against the historical TSV. VS uses the same frozen map and every recovered VS file passed structural/integrity and complete byte-roundtrip checks; no external VS export exists. Do not treat roundtrip success as independent proof of sensor accuracy or final participant membership.

Verify without reconversion, from `Tobias/`:

```powershell
python -B scripts/recovery/run_phase_d.py
```

The main Parquet data occupy 193.33 MB. Original source data remain untouched outside this derived directory.
