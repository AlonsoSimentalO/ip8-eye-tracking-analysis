# Measurement admission and extended results

[Metric definitions](../analysis/metrics.md) distinguishes data support
from validity and the physical interpretation of each measure. In Ismini,
Strict is primary (code 0, at least 80% overall and 50% per bin for standard
global features), with Flexible as sensitivity (0+1, 50% and 30%).
Event, temporal and AOI gates differ. Rebecca's less selective quality
comparison still preserves the frozen primary and sensitivity cohorts.

| Measurement | Evidence and scope |
| --- | --- |
| Pupil diameter | Time-weighted median diameter is available in both studies. Ismini Strict Older minus Younger was −0.495 mm [−0.764, −0.225], attenuating with ability adjustment. Display brightness differs across renderings and the available digital brightness is a proxy. In the local P2M:B1 matched-entry comparison the increase was +0.080 mm [0.031, 0.129]; requiring disjoint windows left 11 people, below the planned estimator threshold. |
| Fixation duration | Ismini uses a qualified candidate aggregate validated in Older–Mixed reference segments. Rebecca uses historical route-local events with verified clocks. These are separate measurement validations. |
| Centroid amplitude and K | Rebecca qualified historical fixation-to-fixation angular displacement and exploratory K. Ismini matched known-label amplitude but native event sequence coverage fell below admission. The 953 Strict held-out triplets yielded 561 I-VT matches and 120 REMoDNaV matches. Neither full-cohort Ismini amplitude nor K entered modeling. |
| Prediction | Tested features were added to task/quality baselines on the same eligible rows and folds. Training-only transforms and participant holdout were used. The tests did not establish robust incremental gains from the new single-metric inputs. |

[Association and diagnostics table](../../runs/2026-11-28_gaze_stage_b_v4/effects.csv) ·
[Stimulus-aligned pupil estimates](../../runs/2026-11-28_gaze_followup_v5/pupil_effects.csv) ·
[Rebecca secondary recognition outcomes](../../runs/2026-11-28_gaze_stage_b_v4/figures/rebecca_secondary_recognition_associations.png) ·
[Held-out extensions](../../runs/2026-11-28_gaze_stage_b_v4/prediction_summary.csv)
