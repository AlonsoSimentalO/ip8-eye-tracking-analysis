# Evidence and reproduction checks

The original consolidation passed 103 repository checks. Synthetic
pre/post comparisons matched fold assignments, predictions and uncertainty
exactly. The full study workspace was also checked against 151 existing
run manifests and 8,618 declared artifacts. This verification included
access-controlled files in the full workspace.

The [artifact catalog](artifact_index.csv) records SHA-256 digests of
the figures and numerical tables included under `runs/`. Full manifests
and individual evidence remain with the named releases in authorized
storage. A clone supports review of the scientific evidence and code,
and synthetic examples with the dependencies installed. Full replay
requires the [authorized data handover](../data/README.md).

The sealed protocol for the historical unfiltered event diagnostic remains
in the original workspace. Complete integrity verification of that
exploratory run requires its original protocol file.

## Replay from checkout artifacts

The Ismini immediate-recall and Rebecca JRD participant-held-out
benchmarks were replayed in an isolated directory using the pinned
configuration, release manifests and hydrated analytical inputs from Git.
The prediction summaries reproduced the frozen results for 164 Ismini
rows and eight Rebecca rows within numerical tolerance. This check used
the existing Windows Python environment. Full reconstruction and a fresh
dependency installation on another machine remain separate checks.

[Consolidation record](../audits/2026-11-29/verification.md) ·
[Reproduction levels](../reproducibility/README.md#reproduction-levels).
