# Adding a model from verified feature tables

Choose the study, analytical unit and target in the
[release index](../analysis/README.md). Start from the named analytical
release and configuration. Obtain authorized access to participant-level
inputs before use.

1. Verify the completed run and table digest with
   `ip8.provenance.store.sealed_file(folder, name)`. It returns the path and
   digest. Record the digest in the new run's source lineage.
2. Check the table key, measurement unit, outcome provenance and eligible
   cohort. Require expected join cardinality. In Ismini use
   `media_interval_id` and `policy` for episode features, adding the AOI
   identifier for dwell. In Rebecca use `segment_id` and policy and retain
   the study, recording, route and condition checks. Trials need their
   verified identity and route keys. Preserve the full ledger and diagnostics.
3. Specify the design/quality baseline and added predictors on the same
   rows. For association reuse `models.statistical` where its estimand and
   uncertainty fit. For prediction use stable person aliases as groups.
   Fit imputation, scaling, selection and tuning only on training
   participants. Retain the participant-level separation and matched test
   rows for baseline and augmented models.
4. Write to a new run with the exact config, source hashes, seeds, model
   estimates, diagnostics and protected prediction tables. Render plots
   from those outputs where practical. Report the outcome units, design,
   estimand and uncertainty procedure.

Reference implementations are [Ismini recall](../../code/ip8/analysis/rq3_phase4.py),
[Rebecca JRD](../../code/ip8/analysis/rebecca_rq3_phase4.py) and
[Stage B with fold-local K transforms](../../code/ip8/analysis/gaze_metrics_stage_b.py).
The studies' native reconstruction is outside these model interfaces.

## Verified replay starting points

After pulling the dataset files through Git LFS and installing
[the statistics environment](../reproducibility/README.md), run these
commands from the repository root. Each writes to a fresh directory.

```powershell
python -B -m ip8 ismini-rq3-phase4 --output runs/replay_ismini_prediction
python -B -m ip8 rebecca-rq3-phase4 --output runs/replay_rebecca_prediction
```

The [data guide](../data/README.md) names the linked learning and route
feature tables. The [validation report](../evidence/validation.md) records
the comparison against the frozen prediction summaries.

## Minimal working example

Run this in the statistics environment. It uses synthetic repeated episodes
and the shared evaluation functions. A zero added predictor gives zero
incremental MAE reduction.

```python
import numpy as np
import pandas as pd

from ip8.evaluation.grouped import grouped_predictions, losses, split_participants

people = pd.DataFrame({"person_alias": list("ABCD"), "condition": [0, 0, 1, 1]})
episodes = people.loc[people.index.repeat(2)].reset_index(drop=True)
episodes = episodes.assign(episode=np.arange(8), outcome=np.arange(8, dtype=float))
config = dict(seeds=[12, 24], fold_count=2, minimum_people=3,
              ridge_penalty=1, bootstrap_seed=408, bootstrap_draws=50)
assignment = split_participants(people, config, strata="condition")
baseline = episodes[["condition"]].to_numpy(float)
gaze = np.zeros((len(episodes), 1))
predicted = grouped_predictions(episodes, assignment, baseline, gaze, config,
                                "episode", "outcome", ["condition"], (0, 7))
effects, _ = losses(predicted, config, family_size=1, outcome="outcome", ceiling=7)
assert effects["mae_gain"] == 0
print(len(predicted), "paired held-out predictions; MAE gain", effects["mae_gain"])
```

Grouped MAE compares paired participant errors. Bootstrap intervals hold
predictions fixed. External generalization requires separate evidence.
