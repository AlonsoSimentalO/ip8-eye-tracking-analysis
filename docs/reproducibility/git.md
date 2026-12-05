# Local Git and research storage

IP8 has a local repository with an unborn `main` branch. The index is
empty and no remotes are configured. Installing IP8 or ignoring files
does not copy or back up the research workspace. Preserve the existing
authorized local data store and its backed-up research releases.

| Class | Boundary |
| --- | --- |
| Code, contract tests, reviewed study configs, lockfiles, live guides | Eligible for review under the root allowlist. Local workflow instructions, tool settings, dependency environments and credentials stay out. |
| Aggregate scientific evidence | Two named held-out figures and one Stage B aggregate prediction summary are explicitly eligible. The figures show model-level results only. The summary contains model/policy labels, sample counts, errors and uncertainty fields. Promote other figures, tables or sanitized manifests individually after content review. |
| Native recordings, exports, participant-level material | Entire study trees, historical archives and source handovers stay in authorized storage. Pseudonymous ledgers, folds, ages, outcomes and held-out predictions remain participant-level research data. |
| Other runs and materials | Original run manifests, diagnostics, individual plots, manuscripts, exact sample keys, authored stimulus media, temporary outputs and local environments stay local. Some contain paths or source identifiers. |

Reproducing the historical unfiltered event diagnostic requires its archived
configuration from the authorized workspace. The file retains the exact bytes
recorded in the release's source manifest.

Use a default-deny allowlist for new root paths. The fallbacks exclude
common credential, temporary, database and participant-data filenames even
under eligible directories. Rules are path-based. Before staging anything,
inspect the candidate contents and review changes against this boundary.

```powershell
git status --short --untracked-files=all
git ls-files --others --exclude-standard
git check-ignore -v -- configs/tools.local.json
git check-ignore -v -- runs/2026-11-28_gaze_stage_b_v4/held_out_predictions.parquet
git ls-files --stage
git remote -v
```

`.gitignore` cannot remove indexed files or erase previous objects. The
initial repository has no commits. Git LFS is unnecessary for the selected
small outputs and supplies no consent or privacy control. A private GitLab
project could host reviewed code and cleared artifacts if the institute
approves the storage, access and retention arrangements. Participant records,
historical video and study archives require their own approved storage
regardless of GitLab visibility.

[Allowlist](../../.gitignore) ·
[Audit and verification](../audits/2026-11-29/verification.md).
