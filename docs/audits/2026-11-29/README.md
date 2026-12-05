# IP8 repository consolidation

## Audit and scope

This consolidation extends the initial inventory (authorized workspace: `docs/audits/2026-11-26/README.md`).
The existing package, study adapters and protected run store already
establish the main pipeline boundaries. The current surface contains 47 CLI
subcommands and 34 study/analysis configurations. The active analysis now
includes Rebecca continuous age and scene recognition, Ismini AOI transfer
to Realistic, pupil and event measurement gates, expanded associations and
held-out prediction, and stimulus-locked follow-ups. The [scientific release
index](../../analysis/README.md) identifies the completed releases, including
versions where the highest suffix alone does not indicate suitability.

The live documentation lagged these changes. Prediction utilities were
implemented inside the Ismini RQ3 workflow and imported by Rebecca and the
new-metric analyses. Some general helpers are still owned by a specific
analysis module, and several feature-stage paths are tied to validated release
locations. Raw sources, participant-level derivatives, and aggregate evidence
are physically adjacent. No Git work tree existed at the start of this pass.
The baseline audit used the local dependencies, existing test suite and
top-level run manifests without fitting new scientific models.

## Consolidation plan

| Decision | Rationale |
| --- | --- |
| Preserve study directories and historical outputs at their current paths | Source files, scripts and releases are used by historical validation hashes, producer workflows or scientific references. Old or duplicate-looking files can serve different evidentiary roles. |
| Retain the logical pipeline and use existing adapters | Core recording and interval views already share contracts. Study-specific linkage and score definitions prevent a universal feature or outcome table. |
| Extract the existing grouped prediction utilities to a neutral module | Three analytical workflows already use the same implementation. Keep cohort construction, outcomes, policies, plot generation and model specifications at their current boundaries. |
| Publish a research release index, measurement definitions and reproduction boundary | Users can begin with an approved table release and verify input hashes before fitting another model. |
| Initialize local Git with a conservative allowlist | Source code and selected aggregate artifacts can be reviewed independently of the protected study workspace. Stage or publish files only after a separate decision. |

## Remaining engineering priorities

1. Document and verify a fresh installation and replay on another machine.
   The local environment was bootstrapped from audited distributions and
   historical commands sometimes require Graphviz, FFmpeg or archived media.
2. Provide approved storage and access instructions for study sources,
   outcome/feature ledgers and hashes. Review cited assets and configuration
   before any sharing decision.
3. Expand independently runnable model and figure entry points where an
   actual reuse case calls for it. Some older commands intentionally combine
   extraction, modeling and plotting, and several pin exact source paths.
4. Consider centralizing generic frame-to-record and report formatting
   helpers if their current coupling blocks further work. Keep saving
   retrievable source versions beside analyst releases. A package hash
   identifies code but does not recover an old snapshot.

[Architecture](../../architecture/README.md) ·
[Reproduction](../../reproducibility/README.md) ·
[Git boundary](../../reproducibility/git.md) ·
[Verification and implementation record](verification.md).
