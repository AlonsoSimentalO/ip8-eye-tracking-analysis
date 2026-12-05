# Reproducible environment

Preserved numerical baseline: CPython 3.10.9, Windows x64, NumPy 2.2.6, and PyArrow 22.0.0. Visualization uses Matplotlib 3.10.8 and versions listed in `requirements-viz.lock`.

## Current environment

`.venv` does not inherit packages from the global interpreter. The configured index returned no distributions during the installation attempt. Audited local distributions were copied into the environment, and the source package was registered through a local editable `.pth` file.

```powershell
python -B -m venv .venv
python -B tools/bootstrap_environment.py
.venv/Scripts/python.exe -B -m ip8 --help
.venv/Scripts/python.exe -m pip check
```

The bootstrap requires the historical distributions and audited base interpreter. Those sources are accessed only during setup. At runtime, NumPy, PyArrow, and Matplotlib load from `.venv`, as checked by a test. This local bootstrap is not claimed to be a cross-platform installer.

Offline environment content and hash inventory (authorized workspace: `docs/reproducibility/offline_environment.json`). Historical dependencies remain unchanged for reproducing earlier recipes.

## Standard installation when distributions are available

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-events.lock
.venv/Scripts/python.exe -m pip install --no-deps -e .
```

Lock files pin versions; local content hashes are recorded separately. This online installation and public availability of every listed version have not been verified. Another Python version or platform requires new checks.

The events lock includes statistics, visualization and core. Install only
the relevant lock for narrower tasks. Use Python 3.10 for the pinned setup.

## Reproduction levels

| Level | Inputs and example |
| --- | --- |
| Package and contracts | With installed dependencies, run `python -B -m ip8 --help` or the synthetic [model example](../architecture/models.md). Many unit tests are synthetic. The full suite also reads representative historical and recovered sources. |
| Native reconstruction | Needs the authorized originals, metadata and release layout specified by `configs/studies/`. See [recovery and resume](../usage.md#recovery-and-resume) and `recover --help`. Full conversion is I/O intensive and needs a new output directory and disk space for the development result. |
| Feature extraction | Needs the recovered study, verified experimental linkage and admitted sources for the selected feature. Check the [release index](../analysis/README.md) for metric-specific gates. For example, `rebecca-rq3-prepare` uses recovered learning and verified JRD data, while the Rebecca event extension also needs the historical export. |
| Association or prediction | For example, `ismini-rq3-phase3 --config configs/studies/ismini_rq3_phase3.json` consumes frozen learning and AOI tables. `rebecca-rq3-phase4` uses the prepared JRD table, temporal/fixation extension features and their admission record. These examples fit models on existing tables without native conversion. For Stage B dependencies see its pinned config and [measurement results](../evidence/measurements.md). |
| Figures and verification | `visualize --study all --from-run runs/repository_v1/quality` renders descriptive quality outputs from the named historical quality run without fitting. The legacy temporal-figure completion command is append-only in its source run and refuses an already completed figure set. It is unsuitable for routine replay against the sealed production directory. |

Use an explicit fresh `--output runs/<name>` for analytical and rendering
workflows where applicable. The test runner saves logs
under a new `runs/` directory. Use the narrower release check for verifying
frozen output hashes without launching any scientific execution.

```powershell
.venv/Scripts/python.exe -B tools/check_release_integrity.py runs/2026-11-28_gaze_stage_b_v4
.venv/Scripts/python.exe -B tools/check_repository.py
```

With no paths the release checker walks top-level run manifests and verifies
their declared artifacts. A passing check attests to the files declared in
those manifests. The migration-era `ip8 verify` is a separate historical
tree comparison. New reports or other later additions can make that
historical comparison differ. Packages retained outside Git are described
in the [storage and version-control boundary](git.md).

## Tools and equivalence

Native Graphviz is used when available. The current fallback uses Quarto WASM and local Edge for SVG/PNG/PDF. Paths are separated into `configs/tools.local.json`, with a portable example in `configs/tools.example.json`. Fonts, versions, and timestamps can change figure bytes.

- Original data and historical releases retain exact hashes.
- Core comparisons check float32 bits and integers without arbitrary tolerances.
- New outputs have their own hashes. Compression and rendering are not required to reproduce historical files byte for byte.
- Counts are exact; comparisons of numerical moments use small, explicitly defined tolerances.
- Exports retain their precision, missingness, and known pixel residuals.
- Integrity checks do not reseal or modify individual study reports.
