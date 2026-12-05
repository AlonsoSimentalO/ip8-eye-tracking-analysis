# Recovered core gaze dataset

Release: `tgd-core-0.1`. Completed: 2026-10-29T17:35:44.431141+00:00.

Valid recordings: **249 / 249**, **114,750,095 samples**.
Separately recovered invalid-flag recordings: **15 / 15**, **2,090 samples**.
Quarantined recordings: **0**.

## Files

- `samples/`: one Parquet file per converted `Valid=1` native recording.
- `invalid_recovered/`: separately recovered `Valid=0` data; do not merge into the main study without review.
- [recordings.parquet](recordings.parquet): exact DB linkage, geometry, conversion status, sample counts and hashes.
- [participants.parquet](participants.parquet): exact source participant IDs and unconfirmed candidate-person aliases; no names or tags.
- [media_intervals.parquet](media_intervals.parquet): route-movie intervals in recording-relative microseconds.
- [manifest.json](manifest.json): full per-recording audit, checksums, quality observations and validation results.
- [summary.json](summary.json): aggregate counts and coverage.
- `manifest/records/`: incrementally committed per-recording audit files.
- `quarantine/`: exception reasons and any incomplete generated outputs; originals are never moved.
- [data_dictionary.md](data_dictionary.md): schema, precision, time, validity and identity conventions.
- [coverage.md](coverage.md): experiment/test/session/condition coverage.

All native float32 values are retained unrounded, including values under code 4. Filter or mask using validity explicitly; do not mistake retained numbers for usable eye tracking. No samples were dropped, interpolated, smoothed, or converted into fixations.
Original sample identity is `(recording_id, sample_index)`. A file contains an entire recording, not just one movie. Stimulus labels are assigned from half-open database movie intervals; all other samples remain present and unassigned.

The completion audit reconciled all 264 database-linked TGD inputs. Four files retain five slightly negative initial relative timestamps; no values were trimmed or shifted. One temporary-only asset group with no database recording/TGD remains in a reference-only quarantine ledger. See [invalid and timing audit](invalid_audit.md) and [completion audit](completion_audit.json).

Use Python 3.10 for the pinned conversion runtime. An explicit PowerShell invocation is:

```powershell
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/recovery/recover_tgd_core.py
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/recovery/audit_recovered_dataset.py
```

Reproduce/resume from the project root: `python scripts/recovery/recover_tgd_core.py`. Dependencies: NumPy 2.2.6 and workspace-local PyArrow 22.0.0. No original data is modified.
