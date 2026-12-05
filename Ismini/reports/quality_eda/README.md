# Step 12: quality assessment and descriptive EDA

Date: 2026-10-30

Start with the [scientific report](report.md), [metric definitions](methods.md), and [seven figures](figures/). Sources are the existing recovered Parquet release and Steps 10/11 metadata. Original files and participant assignments remain unchanged.

## Primary tables

| File | Population / purpose |
|---|---|
| [valid_recording_quality.csv](valid_recording_quality.csv) | 249 database-valid recordings; recommended primary recording table |
| [candidate_participant_quality.csv](candidate_participant_quality.csv) | 81 candidate study-person codes; pooled within person |
| [unclassified_participant_quality.csv](unclassified_participant_quality.csv) | U01/U02/U03, not assigned to study codes |
| [valid_native_participant_quality.csv](valid_native_participant_quality.csv) | 243 exact native identities, represented by release aliases |
| [valid_participant_phase_quality.csv](valid_participant_phase_quality.csv) | Candidate/unclassified person by phase |
| [valid_phase_quality.csv](valid_phase_quality.csv) | Three experimental phases |
| [stimulus_quality.csv](stimulus_quality.csv) | Conditions, routes and six individual stimuli |
| [participant_condition_quality.csv](participant_condition_quality.csv) | Repeated-person condition summaries; use `scope=valid` |
| [movie_interval_quality.csv](movie_interval_quality.csv) | 487 actual movie presentations |
| [invalid_recording_quality.csv](invalid_recording_quality.csv) | 15 invalid-flag recordings, separate from primary results |
| [recording_anomaly_ledger.csv](recording_anomaly_ledger.csv) | Explicit audit markers, no automatic exclusion |

`recording_quality.csv` and `recording_quality.parquet` contain all 264 records with `database_valid`. `participant_quality.csv`, `participant_phase_quality.csv`, `phase_quality.csv`, `all_level_quality.csv` and `aggregate_quality.parquet` retain explicit `scope`, `level`, `label` columns; never pool `valid` and `invalid_flag` without an explicit decision. The valid-only files above avoid that accidental mixture. Empty numeric summary cells mean unavailable/not defined, not zero.

Counts ending `_pct_all_samples` always divide by all source rows of that record/group. `_pct_of_code0_finite` instead uses that eye's finite code-0 gaze count. Pupil fields ending `_binned` use 0.01-mm bins; gaze uses 0.005 display-unit bins. Exact quantile definitions and empty/non-movie extrema are documented in [methods](methods.md).

## Reproduction

From the workspace root, use the same CPython 3.10 interpreter as the recovered release:

```powershell
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/quality/assess_quality.py --limit 5
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/quality/assess_quality.py
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/quality/summarize_quality.py
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/quality/extract_examples.py
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/quality/audit_extreme_coordinates.py
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/quality/plot_quality.py
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/quality/write_report.py
& 'C:\Users\Oscar Alonso\AppData\Local\Programs\Python\Python310\python.exe' scripts/quality/validate_quality.py
```

The source scanner resumes compatible per-recording caches and refuses changed producer code, record metadata or file stats. Do not overwrite/reuse caches after changing definitions; create a new analysis version/output directory. The pilot includes all three Y01 phases plus the shortest valid and longest recordings. The initial complete scan took about 53 seconds on this workstation, excluding aggregation/figures; timing is not a benchmark guarantee.

To regenerate figures without any sample reads, run **only `plot_quality.py`**. It uses `distributions.json.gz`, saved CSVs, one-second aggregate Parquets and the three existing example NPZ files. The two bounded follow-up readers only need running again if those example/audit outputs need regeneration. Summarization and report writing also read caches/aggregates, not gaze samples.

The environment reuses NumPy 2.2.6 / PyArrow 22.0.0 in `.deps/tgd_core_py310` and Matplotlib 3.10.8 in `.deps/experimental_structure_py310`. No additional packages, cloud services or web application were used. See the [Step 11 dependency guide](../../scripts/exploration/experimental_reconstruction_README.md) if plotting dependencies need restoration.

## Saved analytical state and integrity

- `cache/*.json.gz`: per-record exact counts, moments, extrema, integer timestamp/episode histograms and fixed-bin measurement distributions; original sample rows are not duplicated here.
- `time_bins/*.parquet`: one-second per-recording aggregate counts, including genuine zero availability; no assumption of exactly 300 observed rows per second.
- `distributions.json.gz`: compact dataset/phase/group/stimulus histograms and spatial maps sufficient for plotting.
- `examples/*.npz`: three small, actual first-movie windows retaining native fields and sample indices. Their selection is documented in `examples/selection.json`. They are pseudonymous research data, not anonymous or synthetic examples.
- `scan_manifest.json`: metadata hashes, all recovered sample-file size/mtime snapshots, producer hash, completed recording IDs, checks and batch size.
- `pilot_validation.json`: first-five-recording gate with the same checks.
- `summary.json` / `report_statistics.json`: machine-readable totals and report quantities.
- `extreme_coordinate_audit.json`: one bounded reread of O36/1W, recording a single code-0 extreme artifact/sentinel candidate without modifying it.
- `validation.json`: cross-artifact reconciliation, figure/link checks and independent counts for the three actual example windows.

All original files were opened read only; the binary recordings were not reopened or reconverted. Integrity checks include Parquet page checksums for loaded columns, exact source-index continuity, flag-word consistency, full movie-interval sample-count reconciliation, availability/run-count identities, and before/after file snapshots. Metadata/document inputs have before/after SHA-256 hashes. The sample files were not redundantly rehashed in a second full pass; their size/mtime snapshots and read-column checksums are explicit limits of this stage's integrity verification.

All identities are pseudonyms and provisional study codes. Keep these research artifacts local. This assessment performs no inference tests, model training, automatic recording exclusion, source cleaning or eye-movement-event detection.
