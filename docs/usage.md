# Using the shared modules

The entry point is `python -m ip8`. Examples start in the IP8 directory; from another directory, specify `--root C:/path/IP8` before the subcommand.

```powershell
.venv/Scripts/python.exe -B -m ip8 inspect --study all
.venv/Scripts/python.exe -B -m ip8 validate --study rebecca
.venv/Scripts/python.exe -B -m ip8 validate --study ismini --reference-only
.venv/Scripts/python.exe -B -m ip8 reconstruct --study all
.venv/Scripts/python.exe -B -m ip8 quality --study tobias
```

Each command returns its execution directory. `--output` accepts a new directory under `IP8/runs/`. Existing directories are rejected. Repeatable `--recording` selectors accept aliases or UUIDs; `--limit N` declares a bounded execution, not a scientific inclusion rule.

## Recovery and resume

```powershell
.venv/Scripts/python.exe -B -m ip8 recover --study rebecca --recording RE-R034 --output runs/my_conversion
.venv/Scripts/python.exe -B -m ip8 recover --study rebecca --recording RE-R034 --resume runs/my_conversion
```

The first eight selected recordings form the pilot, and the remainder continues automatically if it passes. An error stops execution and preserves partial output in quarantine. Resume requires the same selection, sources, configuration, manifest, and code. Completed Parquet files are verified without rewriting their samples.

The writer preserves float32 values, int64 timestamps, flags, 24 uninterpreted bytes, the eventmonitor word, and headers. It reconstructs both complete files to verify their hashes. Headers contain original metadata and are not anonymous tables for publication.

## External validation

`validate --reference-only` streams exports and compares ten fields. Alignment uses metadata identity and exact timestamps. When a textual identity matches multiple attempts, independent clock ranges must identify a unique match. The origin is not fitted to force agreement.

`--reference-limit N` limits samples from each file and declares the scope. Comparison applies the export's missingness mask and precision; native storage remains unmasked. Pixel projections retain the frozen convention and its limitations.

## Figures and integrity

```powershell
.venv/Scripts/python.exe -B -m ip8 visualize --study all --from-run runs/repository_v1/quality
.venv/Scripts/python.exe -B -m ip8 visualize --study all --from-run runs/repository_v1/structure
.venv/Scripts/python.exe -B -m ip8 diagram
.venv/Scripts/python.exe -B tools/check_repository.py
.venv/Scripts/python.exe -B -m ip8 verify
.venv/Scripts/python.exe -B -m ip8 verify --full
```

Shared figures are descriptive views. Thesis-specific figures remain in their study reports. The renderer uses `dot` on PATH or `configs/tools.local.json`; numerical workflows do not require Quarto or a browser.

The test runner creates a new evidence directory under `runs/`.
`verify` compares the migration-era snapshot against current paths, sizes
and modification times. `--full` adds SHA-256 and can take several minutes.
Later study-tree additions can appear as differences. For declared
artifacts in current runs use `tools/check_release_integrity.py`. See the
[reproduction guide](reproducibility/README.md) for the distinct scopes.

## Analytical commands

Use `python -m ip8 --help` for the command inventory and
`python -m ip8 <subcommand> --help` for options. Start from the
[scientific release index](analysis/README.md) when the aim is to inspect
or reuse a validated result. Recent workflows include `rebecca-rq3-age`,
`rebecca-rq3-recognition`, `ismini-aoi-realistic`, `gaze-metrics-stage-a`,
`gaze-metrics-stage-b` and `gaze-followup`. Choose the intended configuration
and retain the expected dependencies named in it. These workflow commands
may compute new outputs; inspection of validated results uses their manifests
and tables directly.
