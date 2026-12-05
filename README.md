# IP8 eye-tracking research repository

IP8 reconstructs three historical Tobii studies and tests which measurements
of route-learning gaze are associated with age, spatial ability and
subsequent task performance. Models and outcomes are study-specific.
The shared [Python package](code/ip8) supplies reconstruction, validation,
feature extraction and analytical infrastructure.

| Study | Recovered archive | Current analytical scope |
| --- | --- | --- |
| Ismini Lokka | 264 recordings, 249 marked valid, 114,752,185 samples total | RQ1–RQ3, Mixed AOI dwell, Realistic transfer sensitivity, pupil and local turn-recall analyses. [Study evidence](docs/evidence/ismini.md) |
| Rebecca Meier | 59 recordings, 7,058,052 samples | JRD and scene recognition, age adjustment, pupil, centroid amplitude and exploratory K. [Study evidence](docs/evidence/rebecca.md) |
| Tobias Cervenka | 48 recordings, 4,711,223 samples | Gaze, experimental and response linkage, and quality assessment. VS performance modeling depends on verified scoring evidence; PS is auxiliary. [Study evidence](docs/evidence/tobias.md) |

## Start here

Read the [datasets and access guide](docs/data/README.md) for the core
schemas, release inventory and workspace layout. The sample-level
and behavioral releases require separately authorized access.

From the IP8 directory in the authorized workspace:

```powershell
.venv/Scripts/python.exe -B -m ip8 --help
.venv/Scripts/python.exe -B -m ip8 inspect --study all
.venv/Scripts/python.exe -B tools/check_repository.py
```

CLI help works with the installed package and core dependencies.
Study inspection and parts of the full test suite require the local research
files. For setup and data requirements, see [reproduction](docs/reproducibility/README.md)
and [CLI usage](docs/usage.md).

- [Architecture](docs/architecture/README.md) traces source, study, analytical,
  feature, model and reporting stages.
- [Scientific release index](docs/analysis/README.md) maps each result to its
  authoritative release, configuration and evidence.
- [EDA figures](docs/evidence/eda.md) covers tracking quality, native clocks,
  gaze distributions and task coverage for the three studies.
- [Metric reference](docs/analysis/metrics.md) lists definitions, assumptions
  and study-specific differences.
- [Model integration](docs/architecture/models.md) shows how to work from
  verified analytical tables using the shared grouped evaluation code.
- [Project history](docs/evidence/history.md) summarizes the scientific
  chronology. [Repository audit](docs/audits/2026-11-29/README.md) records
  consolidation, verification and open dependencies.

## Workspace and local version control

`code/ip8/` contains operational code, `configs/studies/` names the
scientific configurations and `runs/` stores new, separately versioned
executions. The study directories retain original data, verified releases,
historical scripts and interpretation reports at their established paths.
The linked evidence is included in a clone. Data-dependent commands
require a separate authorized copy of the research workspace.

[Git inclusion policy](docs/reproducibility/git.md) explains the local
allowlist and the storage boundary for restricted data.
