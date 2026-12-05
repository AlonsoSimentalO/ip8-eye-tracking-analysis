"""Evidence-qualified RQ2 closure across support, contrasts and similarity readiness."""
import pandas as pd
from ip8.analysis.event_gate_report import table
from ip8.io.tables import write_json


def reports(out, cfg, tables):
    audit = pd.DataFrame(tables['support_audit']); contrasts = pd.DataFrame(tables['conditional_contrasts'])
    anchors = pd.DataFrame(tables['anchor_choices']); reproduction = pd.DataFrame(tables['covariance_reproduction'])
    at_anchor = []
    for row in anchors.to_dict('records'):
        if row['status'] != 'supported_anchor': continue
        d = contrasts[(contrasts.family == row['family']) & (contrasts.MRT40 == row['MRT40']) & (contrasts.VSM24 == row['VSM24'])]
        at_anchor.extend(d.to_dict('records'))
    anchor_table = pd.DataFrame(at_anchor)
    primary_support = audit[(audit.context == 'primary') & (audit.radius_points == cfg['primary_support_radius_points'])]
    m6 = pd.DataFrame(tables['rendering_age_contrasts'])
    sensitivity = pd.DataFrame(tables['sensitivity_age_contrasts'])
    estimator = pd.DataFrame(tables['estimator_age_sensitivity'])
    write_json(out/'summary.json', {
        'stage': 'Ismini RQ2 ability-conditioned A-D complete', 'new_model_specifications': 0,
        'covariance_recovery_reproductions': len(reproduction), 'formal_equivalence_tests': 0,
        'support': primary_support.to_dict('records'), 'anchors': anchors.to_dict('records'),
        'supported_contrast_evaluations': len(contrasts),
        'anchor_age_contrasts_95_exclude_zero': int(((anchor_table.lower_95 > 0) | (anchor_table.upper_95 < 0)).sum()) if len(anchor_table) else 0,
        'similarity_status': 'unresolved; no independently justified practical equivalence margin',
        'scope': 'MRT40/VSM24 ability branch only; route-performance branch not started'})
    for version in cfg['versions']:
        d = contrasts[contrasts.version == version]
        local = primary_support[primary_support.version == version]
        selected = anchor_table[anchor_table.version == version]
        repro = reproduction[reproduction.version == version]
        files = ['01_score_distributions', '02_joint_support', '03_age_ability_contrasts', '04_context_support', '05_subset_sensitivities']
        text = f'''# Ismini RQ2: {version}

Date: {cfg['date']}. {'Primary policy' if version == 'Strict' else 'Sensitivity policy'}.
Same score-screen settings, original feature definitions and matched report/figure
scope. No human matching, new gaze metrics, score bins or new model specification.

## Stage A: actual support

{table(local[['family', 'eligible_episodes', 'eligible_people', 'Younger_people', 'Older_people', 'supported_observed_profiles', 'people_near_any_supported_profile']])}

The primary screen is +/-2 points in **both** MRT/VSM, >=3 unique people per age,
and inside both age-specific joint convex hulls. This is a transparent, permissive
minimal-redundancy screen, not evidence of exchangeability, adequate power or
close cognitive equivalence. Radius1/4 diagnostics are reported without replacing
radius2 based on favorable gaze outcomes. Neighborhoods can overlap; profile
counts are not independent comparisons or additional people.

Complete person/episode registries and all support flags remain in A_support.
No participant is discarded, and original models are not refitted on a trimmed
population. Model-derived contrasts still rely on the original linear framework,
including information outside local neighborhoods. Support does not remove those
assumptions, residual quality imbalance or age/ability confounding.

## Stage B: equal-score contrasts at the fixed Strict anchor

{table(selected[['feature', 'model', 'MRT40', 'VSM24', 'Younger_people', 'Older_people', 'estimate', 'lower_95', 'upper_95']])}

Each curve holds the nonfocal score at its recorded Strict anchor and evaluates
integer focal scores only when supported under this policy. Original M4 and M5
are separate models. They do not jointly contain age-by-MRT and age-by-VSM, nor
age-by-ability-by-rendering interactions. Their age contrasts are constant across
renderings by assumption; pooled curves are not independent condition-specific
effects. M6 provides a separate rendering sensitivity and is not silently combined
with M4/M5.

Covariance recovery reproduces {len(repro)} original model/endpoint fits under
unchanged memberships, responses, design, score scaling and optimizer rules.
Reproduction error is checked for every coefficient, SE and interval endpoint.
Full beta/covariance/design/response/group arrays are now saved under covariance/.
Cross-covariance terms enter each contrast variance. No covariance is reconstructed
by adding SEs. These are reproduction fits, not new model searches or independent
replications. Confidence intervals are pointwise, exploratory and normal-Wald,
not simultaneous, finite-sample corrected or measurement-error-adjusted bands.

## Stage C: similarity assessment

**Practical equivalence remains unresolved.** The available project evidence
does not justify a scientifically negligible difference for these operational
metrics. Decoder agreement, MFD's aggregate-validation tolerances and numerical
precision cannot supply that margin. No TOST, post-hoc margin search or equivalence
decision is performed. Intervals containing zero do not demonstrate similarity;
failure to establish equivalence also does not prove difference.

## Stage D: existing sensitivities and limitations

Reused M3, original common-membership/no-Realistic age coefficients, M6 contrasts
and primary participant-cluster OLS appear in B_contrasts. Unsupported anchor/context
combinations are flagged and not promoted to locally supported inferences. Strict
and Flexible share the Strict anchor, so a changed reference score cannot create
an apparent policy difference. Their eligibility populations still differ.

Tracking quality adjustment is conditional modeling, not recovery of missing gaze
or a causal age effect. Calibration, inferred human/age codes, W1 scores, historical
score-label uncertainty, selective Younger-Realistic coverage and model linearity
remain. MFD event reconstruction/censoring and temporal stimulus-content limits
remain additional qualifications. Comparable scores do not establish comparable
cognitive strategies, baseline ability, behavior or visual exposure histories.

## Figures (PNG/SVG/PDF)

'''+ '\n'.join('- ['+name+'](figures/'+name+'.png)' for name in files)+'''

[Full scientific report](../README.md), [direct comparison](../Comparison/README.md).
'''
        (out/version/'README.md').write_text(text, encoding='utf-8')
    comparison = f'''# RQ2 Strict/Flexible comparison

Date: {cfg['date']}. Same score-screen rule, same Strict-derived anchors and
unchanged metric definitions. Different original analytical populations remain.
No new matching or restricted-sample model fits.

## Support

{table(primary_support[['family', 'version', 'eligible_people', 'supported_observed_profiles', 'people_near_any_supported_profile']])}

## Anchor contrasts

{table(anchor_table[['feature', 'version', 'model', 'MRT40', 'VSM24', 'estimate', 'lower_95', 'upper_95']])}

Support thresholds are exploratory operational choices. Wider radius4 means
looser score proximity, not evidence that ages are cognitively comparable. No
result under one policy counts as an independent replication of the other.

- [Radius sensitivity](figures/01_support_sensitivity.png).
- [Equal-score contrasts](figures/02_contrast_comparison.png).
- [Rendering-specific local support](figures/03_rendering_support.png).

All have PNG/SVG/PDF copies. Unverified contexts are withheld rather than extrapolated.
Original unsupported-context estimates remain in the source-linked tables as
diagnostics, not evidence of comparability.

Similarity remains unresolved because no independent practical equivalence
margin is justified. [General report](../README.md).
'''
    (out/'Comparison/README.md').write_text(comparison, encoding='utf-8')
    qualifiers = contrasts[(contrasts.lower_95 > 0) | (contrasts.upper_95 < 0)]
    robust_nonzero = estimator[(estimator.lower_95 > 0) | (estimator.upper_95 < 0)]
    text = f'''# Ismini RQ2 A-D: comparable spatial ability and gaze

Completed **{cfg['date']}**. Ability-conditioned branch only. Original RQ1 and all
source data remain intact. No route-performance scoring, new gaze extraction,
matching, low/high groups, new model specification or predictive training.

## Scientific question and bounded conclusion

Within score combinations supported by both age groups, how large and uncertain
are gaze-summary differences between Younger and Older people at comparable
MRT40/VSM24, conditional on design and tracking support?

**The common-score region is narrow, and comparison is model-dependent. These
data support a limited set of conditional contrasts, not a general demonstration
that younger-low-ability and older people have the same gaze patterns. Practical
similarity remains unresolved, rather than accepted or rejected.** The report
does not equate a CI including zero with cognitive equivalence.

## A. Common-support investigation

Reused frozen participant/episode registries with 81 registered people and 483
episodes. Ability/support audits count unique people, not repeated gaze episodes.
MRT/VSM values are used exactly as supplied, including negative VSM and ceiling
scores. All source people and eligibility flags remain documented.

Neighborhood settings were explored using scores/eligibility only before new
contrast calculations: +/-1,2,4 raw points in both scores. The primary illustration
uses radius2, >=3 unique people per age and membership in both joint convex hulls.
Raw score increments are interpretable instrument units but are not validated
cognitive matching tolerances. Three is a minimal redundancy choice, not a power
threshold. These are analyst choices, not preregistration or calibrated common
support guarantees. The radius1/4 results show how much they matter.

{table(primary_support[['family', 'version', 'eligible_episodes', 'eligible_people', 'supported_observed_profiles', 'people_near_any_supported_profile']])}

The profile universe is the observed unique eligible score pairs within each
endpoint family/policy, reused for context diagnostics. A profile is not a matched
pair or an independent sample. Convex hulls prevent some joint extrapolation but
can span sparse areas; the local-count screen is an additional imperfect safeguard.
No common cohort is constructed or substituted for the original fitted cohorts.

Detailed support by Abstract/Mixed/Realistic and common/no-Realistic subsets appears
in A_support. Missing local support is a scientific result; no wider neighborhood
was substituted to rescue a contrast. The score-only anchor rule is medoid selection
among Strict-supported observed profiles in full-81 standardized score distance,
with numeric tie-breaking. Flexible retains the same reference score combination.

{table(anchors)}

Anchors differ between endpoint families because actual eligible people differ.
They are lower or central relative to the Younger score distribution, not a formal
"low ability" class. Neither a single score nor a region names a new participant group.

## B. Contrasts from existing models and recovered covariance

M3 and original sensitivity/M6 contrasts were reused directly. M4/M5 full fixed-effect
covariance matrices were not persisted in the previous coefficient tables, so
**{len(reproduction)} original fits were reproduced solely for covariance export**.
The exact original membership order, response, score scaling, quality decomposition
and shared model engine were used. Every coefficient, SE and 95% interval endpoint
must agree within 1e-5 native units. No new model formula, restricted fit or optimizer
selection was introduced. This is computational reproduction, not extra evidence.

{table(reproduction[['version', 'feature', 'model', 'episodes', 'people', 'maximum_original_estimate_SE_interval_error']])}

For M4, the age contrast is beta_Older + zMRT*beta_Older_x_MRT. Its variance
uses the full covariance matrix; M5 is analogous for VSM. Random intercepts are
not subtracted between selected individuals: these are population fixed-effect
contrasts at the same scores, quality and design. Score support alone does not
establish that all other covariates are balanced or supported identically.

Only supported integer-grid evaluations are reported, with the other score fixed
at the anchor. Gaps in support remain gaps in the plots. Pointwise bands do not
establish simultaneous coverage of a score interval. Additive model assumptions
permit a pooled age contrast; no unsupported rendering-specific interaction is
invented. Original unrestricted fit information contributes to the estimates,
so these are not local nonparametric effects or a within-neighborhood experiment.

### Anchor estimates

{table(anchor_table[['feature', 'version', 'model', 'MRT40', 'VSM24', 'Younger_people', 'Older_people', 'estimate', 'lower_95', 'upper_95']])}

There are {len(qualifiers)} supported M4/M5 grid evaluations with pointwise 95%
intervals excluding zero, out of {len(contrasts)} total supported evaluations.
These counts are descriptive, not a multiplicity-adjusted discovery analysis or
independent comparisons. Full curves/uncertainty are reported regardless of sign.

## C. Can practical similarity be established?

The analysis plan and measurement validation provide no independent basis
for an equivalence margin on these endpoints. Technical reproduction
tolerances, code0/code1
stability and the approximate 17-ms MFD reference error are not clinical/cognitive
equivalence margins. We therefore performed **zero formal equivalence tests**.

No post-hoc equivalence margin is chosen to contain these intervals. A failed or
unperformed equivalence test is not proof of difference, and an interval covering
zero is not proof of similarity. Scientifically justified margins and adequate
measurement credibility would be needed before a future equivalence claim. The
current A-D execution is complete with this limitation; it is not an unfinished
TOST pipeline or a promise that extra complexity will establish similarity.

## D. Reused sensitivity evidence and interpretation

The original M3/common-set/no-Realistic constant age contrasts are reused with
anchor support flags. Existing M6 age contrasts are reused only as such; they
do not jointly estimate age-by-ability-by-rendering. Some contexts lack supported
anchors and are explicitly withheld from local interpretive plots.

{table(m6[['feature', 'version', 'condition', 'Younger_people', 'Older_people', 'supported']])}

The primary participant-cluster OLS sensitivity is also copied without refitting.
{len(robust_nonzero)} copied OLS age intervals exclude zero. Their differences
from MixedLM are estimator sensitivity, not a reason to select the stronger result.
All sensitivity estimates remain available, including unsupported-context values
that cannot be promoted as local age comparisons.

Quality and rendering remain material. Ability conditioning does not repair
calibration or signal selection and can change the age estimand; no causal age
effect, mediator or mechanism is identified. W1 ability timing, inferred human/age
codes, published score-label uncertainties, selective Younger-Realistic coverage,
linearity, residual structure and repeated-observation limitations are inherited
from RQ1. MFD is approximate, often censored and not independently validated across
both ages; Temporal RMS is stimulus-content-dependent. Similar metric values
would not establish shared cognitive strategies or equivalent performance.

## Deliverables and reuse

- [Strict report and five figure families](Strict/README.md).
- [Flexible report and the same five families](Flexible/README.md).
- [Direct comparison and three figure families](Comparison/README.md).
- A_support/: all registered person/context coverage, eligible people, all
  profile/radius flags and local membership, including zero-support contexts.
- B_contrasts/: anchors, all curve-support flags, supported contrasts, original
  sensitivity/estimator/rendering contrasts and reproduction checks.
- covariance/: full recovered matrices, beta/design/response/groups and optimizer
  logs. C_similarity_decision.json records why no equivalence test was run.
- validation.json, source_manifest.json, protocol_before_new_contrasts.json,
  environment.json, execution_code_snapshot.zip and run.json preserve reproducibility.

All original recovery, SurveyMonkey integration, supplied-score import, feature
generation, eligibility, 81-person scaling and model designs were reused. New work
is score-support assessment, valid conditional contrast calculation and interpretation.
No participant is dropped from source registries. Local support flags limit which
predictions are interpreted; they do not alter fitted source memberships.

The route-performance alternative has **not** been executed: it requires a bounded
current-outcome readiness audit and a separate temporal/route/scoring definition.
No video processing is needed for this ability-based branch. Current moving-video
player windows are not substituted for the four frozen analytical features.

## Reproduction and next steps

```powershell
.venv/Scripts/python.exe -B -m ip8 rq2-ability --output runs/<new_directory>
.venv/Scripts/python.exe -B tools/check_repository.py --output runs/<new_checks>
```

Use configs/studies/ismini_rq2.json and the current shared modules. New writes stay
under runs/; frozen RQ1 outputs remain unchanged. Review support/uncertainty before
deciding whether a separately justified equivalence margin or route-performance
branch is worth pursuing. No automatic new metric, model family, scoring or RQ3.

Methodological background is recorded in the [analysis plan](../../docs/analysis/ismini_rq2_feasibility_and_reuse.md),
including [Lakens (2017)](https://doi.org/10.1177/1948550617697177) on meaningful
equivalence bounds and [Stuart (2010)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2943670/)
on common support. These do not validate our operational neighborhood choices or
turn this observational age comparison into a randomized/causal analysis.
'''
    (out/'README.md').write_text(text, encoding='utf-8')
    return {'A_support_complete': True, 'B_contrasts_complete': True, 'C_similarity': 'unresolved_no_justified_margin',
            'D_sensitivity_and_reports_complete': True, 'covariance_reproductions': len(reproduction),
            'supported_contrasts': len(contrasts), 'equivalence_tests': 0, 'new_model_specifications': 0}
