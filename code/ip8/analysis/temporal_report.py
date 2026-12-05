"""Matched scientific reports for the temporal supplement, with explicit estimands."""
import numpy as np
import pandas as pd
from ip8.analysis.preparation import write_table
from ip8.analysis.event_gate_report import table,records
from ip8.analysis.phase5_report import LIMITATIONS
from ip8.io.tables import write_json

TEMPORAL_LIMITATIONS=LIMITATIONS.replace('No gaze metrics were added and no subsequent phase was started.',
    'This supplement adds temporal RMS only. No other metric family, other RQ or further stage was started.')


def reports(out,cfg,results,compared,raw_candidates,bins,sensitivity,checks,samples,moment_rows):
    summary={'date':cfg['date'],'source_samples':samples,'registered_episodes':len(raw_candidates),
             'generation_moment_rows':moment_rows,'new_endpoint':'temporal_rms_change','versions':{}}
    sensitivity_frame=pd.DataFrame(sensitivity)
    paired=[]
    for version,(tables,stats,fitted) in results.items():
        directory=out/version;primary=[r for r in tables['coefficients'] if r['model']=='M3_quality' and r['term']!='Intercept']
        diagnostics=pd.DataFrame(tables['model_diagnostics'])
        registry=pd.read_parquet(directory/'episode_registry.parquet')
        selected=registry[registry.eligible]
        selected_people=selected.drop_duplicates('person_alias')
        coverage=registry.groupby(['age_group','condition']).agg(registered=('media_interval_id','size'),
            eligible=('eligible','sum'),twenty_bin_eligible=('eligible_twenty_bins','sum')).reset_index()
        persons=selected.groupby(['age_group','condition']).person_alias.nunique()
        coverage['eligible_people']=[int(persons.get((r.age_group,r.condition),0)) for r in coverage.itertuples()]
        write_table(directory/'temporal_coverage',records(coverage))
        descriptive=[]
        for (age,style),g in selected.groupby(['age_group','condition']):
            values=g.temporal_rms_change
            descriptive.append({'age_group':age,'condition':style,'episodes':len(g),'people':g.person_alias.nunique(),
                'mean_change':float(values.mean()),'median_change':float(values.median()),
                'q25':float(values.quantile(.25)),'q75':float(values.quantile(.75)),
                'mean_early_rms':float(g.early_rms_mean.mean()),'mean_late_rms':float(g.late_rms_mean.mean())})
        write_table(directory/'endpoint_descriptives',descriptive)
        variables=[]
        for age,g in selected_people.groupby('age_group'):
            for field in ['MRT40','VSM24','Expertise','LanguagesSpoken']:
                values=pd.to_numeric(g[field],errors='coerce')
                variables.append({'age_group':age,'variable':field,'people':len(g),'available':int(values.notna().sum()),
                                  'median':float(values.median()),'mean':float(values.mean())})
        write_table(directory/'participant_variable_composition',variables)
        demographic=[]
        for age,g in selected_people.groupby('age_group'):
            for field in ['Gender','SleepHours','NewLanguageLearning','MemoryTraining','EducationalLevel']:
                for value,count in g[field].fillna('MISSING').value_counts().items():
                    demographic.append({'age_group':age,'variable':field,'source_category':str(value),'people':int(count)})
        write_table(directory/'demographic_composition',demographic)
        cases=[]
        for code in ['Y01','O08','O35','Y40']:
            for row in registry[registry.candidate_code==code].to_dict('records'):
                cases.append({k:row.get(k) for k in ['candidate_code','person_alias','recording_alias','recording_id',
                    'media_interval_id','phase','route','condition','start_us','stop_us','phase4_eligible',
                    'temporal_rms_change','raw_temporal_rms_change','minimum_early_late_support_percent','eligible','eligibility_reason']})
        write_table(directory/'case_walkthroughs',records(pd.DataFrame(cases)))
        both=sensitivity_frame[(sensitivity_frame.version==version)&sensitivity_frame.eligible_10&sensitivity_frame.eligible_20]
        delta=(both.change_20-both.change_10).abs()
        quality={'version':version,'eligible_10_episodes':len(selected),'eligible_10_people':selected.person_alias.nunique(),
            'eligible_20_episodes':int(registry.eligible_twenty_bins.sum()),
            'eligible_20_people':registry[registry.eligible_twenty_bins].person_alias.nunique(),
            'common_10_20_episodes':len(both),'median_abs_resolution_change':float(delta.median()),
            'max_abs_resolution_change':float(delta.max()),'primary_M3_estimator':diagnostics.loc[diagnostics.model=='M3_quality','estimator'].iloc[0],
            'fallback_models':int(diagnostics.estimator.str.contains('OLS').sum()),'models_estimated':int((diagnostics.status=='estimated').sum())}
        write_json(directory/'temporal_summary.json',quality);summary['versions'][version]=quality
        paired.extend({'version':version,**r} for r in descriptive)
        interactions=[r for r in tables['coefficients'] if r['term'].startswith('Older_x_')]
        text=f'''# Temporal RMS Phase 5 supplement: {version}

Completed {cfg['date']}. **{'Primary analytical view' if version=='Strict' else 'Sensitivity analytical view'}**.
All 483 episodes retained; {len(selected)} eligible episodes / {selected.person_alias.nunique()} people
for the primary ten-bin temporal analysis. No original samples or validity strata
were discarded at generation. The other view has identical scope and deliverables.

## 1. Endpoint and meaning

Divide each verified learning episode into ten equal-duration bins. Within each
bin, compute time-weighted RMS distance around that bin's own gaze centroid.
**Temporal RMS change = mean of last three bin RMS values minus mean of first
three bin RMS values.** Positive values indicate greater observed local dispersion
late in this episode; negative values indicate less. Units are normalized screen
distance, not milliseconds, degrees, cognitive load or learning rate.

This is different from whole-episode RMS, first/last centroid displacement and
RMS across all early/late samples pooled together. Relative time does not identify
intersections or semantically comparable moments. Duration, route and moving scene
content remain relevant. Twenty bins are a declared resolution sensitivity, not
an outcome-selected preferred definition. No new fixation/saccade metrics were added.

## 2. Complete generation, then analytical selection

The generation ledger contains every observed validity pair and left/right/both
coordinate projection, with all-domain and on-display moments explicitly tagged.
The all-domain ledger retains codes 2-4 and off-display inputs; the raw numerical
candidate is stored for every episode. Stored sufficient statistics reconstruct
RMS without rereading or deleting source samples. Separate analytical views select
the appropriate strata and projections, retaining every episode and failure reason.

{version} uses {'validity 0' if version=='Strict' else 'validity 0+1'} on-display
contributions at the analytical stage, then unchanged whole-episode Phase4
eligibility plus >={cfg['temporal_bin_support_percent'][version]}% observed support
in **every** early/late bin. No thresholds were tuned to model outcomes. Middle
bins retain their Phase4 constraints; they do not enter the early/late contrast.
Missing bins are not interpolated or zero-filled. Generation and eligibility are
separate, but choosing input strata changes the measurement, not merely its row count.

{table(coverage)}

Twenty-bin sensitivity: {quality['eligible_20_episodes']} episodes /
{quality['eligible_20_people']} people. Among {len(both)} episodes eligible under
both resolutions, median absolute change is {quality['median_abs_resolution_change']:.5f}
and maximum {quality['max_abs_resolution_change']:.5f}. These are parameter/estimand
differences, not test-retest reliability or a reason to choose the stronger association.

## 3. Descriptive endpoint and participant composition

{table(pd.DataFrame(descriptive))}

{table(pd.DataFrame(variables))}

All supplied MRT/VSM and demographic links are reused, not rescored/imputed.
Demographic codes remain source categories; exact ages remain unavailable.
Every eligible episode is used. Descriptive plots show repeated episodes; person/
style ability plots average eligible routes and have no fitted inferential trend.

## 4. Model sequence and primary association estimates

M1 includes age group, rendering, route and part. M2 adds continuous MRT/VSM.
M3 adds between-person mean support and within-person deviation, per 10 percentage
points. M4/M5 add age-by-MRT/age-by-VSM separately; M6 adds exploratory age-by-style.
Participants are the grouping unit. Same fixed full-81 score scaling and numerical
acceptance/fallback rules as v1; all models are attempted rather than selected by
significance. Signed change is modeled on its native scale with Gaussian models.

Primary M3 estimator: **{quality['primary_M3_estimator']}**.

{table(pd.DataFrame(primary)[['term','estimate','lower_95','upper_95']])}

Intervals are pointwise 95% conditional uncertainty. Mixed fits use asymptotic
normal Wald intervals; declared boundary/failed mixed fits use same-design
participant-cluster CR1 OLS and G-1 t intervals. There is no small-sample
Kenward-Roger correction or multiplicity-adjusted confirmatory claim.

## 5. Interactions and sensitivity

{table(pd.DataFrame(interactions)[['model','term','estimate','lower_95','upper_95']])}

S_common_M3 fixes the Strict ten-bin eligible IDs across both views.
S_no_realistic_M3 omits the least balanced rendering only as a declared diagnostic.
S_window20_M3 uses twenty-bin values and its documented eligibility, so endpoint
resolution and membership can both change. S_raw_M3 uses unfiltered raw candidates
on the identical primary cohort/design: this is a numerical measurement diagnostic,
not primary physiological evidence. Codes 2-4 can create artificial gaze changes.

Primary M3 always has a cluster-OLS estimator/covariance sensitivity and every
eligible participant has fixed-variance deletion influence. No influential
participant is automatically removed. Repeated routes do not increase the number
of independent age/ability measurements. Younger-Realistic remains selective.

## 6. Diagnostics and numerical regression

{table(diagnostics[['model','episodes','participants','fixed_parameters','design_rank','status','estimator','ICC','standardized_residual_max_abs']])}

{quality['models_estimated']}/{len(cfg['models'])} specified fits estimated;
{quality['fallback_models']} use the declared OLS fallback. Optimizer failures and
warnings are retained. A boundary intercept is not forced to look identifiable.
Each fixed-effect vector is independently checked by block GLS equations.
Residual shape/group variance, covariance/rank, pointwise uncertainty and finite-
sample limits remain visible; in-sample diagnostics are not prediction validation.
Fallback rows explicitly record that no random intercept was estimated.

The moment reconstruction reproduces global frozen Phase4 RMS and direct native
bin calculations for every episode/view, before model fitting. All source validity
strata remain in generation. Exact integer source intervals and clipped forward
time weights preserve timing; observed source cadence is separately recorded.

## 7. Linkage and ordinary/exceptional cases

Exact media_interval_id connects generated moments to the same recording/native
participant keys and supplied-score linkage as Phase4. The fixed Y01, O08, O35 and
Y40 walkthrough table documents how ordinary/missing-phase and historical-score
qualifications carry into temporal eligibility. Missing O08 combinations are not
fabricated; no new identity inference or source submission selection is performed.
Frozen protocol-to-data diagrams and source relationships remain in the prior
reconstruction; this stage adds temporal measurements, not a second reconstruction.

## 8. Scientific limits and stop boundary

{TEMPORAL_LIMITATIONS}

This is an exploratory supplement after earlier results were reviewed. A different
endpoint and tighter temporal coverage change the estimand/cohort; differences
from v1 global RMS/entropy estimates cannot be attributed solely to temporal
information. No new question, prediction model or other metric family is started.

## Tables and figures

All CSV tables also have Parquet versions:

'''
        text+='\n'.join(f'- [{p.stem}]({p.name})' for p in sorted(directory.glob('*.csv')))
        text+='\n\nFigures (also SVG/PDF):\n\n'+'\n'.join(f'- [{p.stem}](figures/{p.name})' for p in sorted((directory/'figures').glob('*.png')))
        (directory/'README.md').write_text(text+'\n',encoding='utf-8')
        write_json(directory/'data_dictionary.json',{'endpoint':'mean last3 local-bin RMS minus mean first3 local-bin RMS',
            'primary_resolution':10,'units':'signed normalized screen distance','eligibility':'separate analytical view, all generation strata and registry rows retained',
            'S_raw_M3':'unfiltered numerical sensitivity on identical primary cohort, not quality-certified gaze',
            'model_membership':'response values and transformed covariates included per model',
            'censoring':'no interpolation of unsupported bins; no event detector is used'})
    comp=out/'Comparison';write_table(comp/'endpoint_descriptives_comparison',paired)
    effects=[r for r in compared['tables']['coefficients'] if r['model']=='M3_quality' and r['term'] in ['Older','MRT_z','VSM_z','Mixed','Realistic']]
    text=f'''# Temporal RMS: direct analytical-view comparison

{cfg['date']}. Strict primary, Flexible sensitivity. Both begin with the same
complete unfiltered validity-stratified generation ledger. No source row or
episode is deleted. Analytical input selection and cohort eligibility are explicit.

{table(pd.DataFrame(effects)[['term','Strict_estimate','Strict_lower_95','Strict_upper_95','Flexible_estimate','Flexible_lower_95','Flexible_upper_95']])}

These are overlapping cohorts, not independent replications. A coefficient
difference is descriptive, not a test of independent estimates or a causal mask
effect. Compare common-set, twenty-bin, raw-input and cluster-OLS results without
selecting a favored result. Validity/projection choice and available exposure
change the measurement; quality adjustment does not recover missing gaze.

No scalar equivalence between temporal and v1 global RMS/entropy is claimed.
They measure different properties, and their eligible cohorts differ.

Tables (also Parquet):

'''
    text+='\n'.join(f'- [{p.stem}]({p.name})' for p in sorted(comp.glob('*.csv')))
    text+='\n\nFigures (also SVG/PDF):\n\n'+'\n'.join(f'- [{p.stem}](figures/{p.name})' for p in sorted((comp/'figures').glob('*.png')))
    (comp/'README.md').write_text(text+'\n\n'+TEMPORAL_LIMITATIONS,encoding='utf-8')
    write_json(out/'summary.json',summary)
    (out/'README.md').write_text(f'''# Ismini RQ1 Phase 5: temporal RMS supplement

Completed {cfg['date']}. Full extraction and association supplement for **one new
endpoint**, temporal RMS change. No fixation/saccade endpoint, other RQ or prediction
training was started. Phase5 v1 and all source/frozen results remain unchanged.

- [Strict primary report](Strict/README.md)
- [Flexible sensitivity report](Flexible/README.md)
- [Direct comparison](Comparison/README.md)
- [All raw episode candidates](generation/raw_episode_candidates_all.csv)
- [Complete validity/projection/domain moment ledger](generation/moments_all_validity_strata.parquet)
- [Every analytical bin view](bin_views_all.csv), [definition sensitivity](definition_sensitivity.csv)
- [Numerical regressions](numerical_regressions.csv), [validation](validation.json), [sources](source_manifest.json)
- [Fixed before-extraction/modeling protocol](protocol_before_extraction_and_modeling.json)

Generation retains all **483 episodes / 81 registered people / {samples:,} source
samples**, including native codes 2-4 and off-display contributions. It produces
{moment_rows:,} labeled moment rows, not a quality-selected sample. Statistical
views are assembled afterward. Primary definition: last-three-bin mean RMS minus
first-three-bin mean RMS over ten relative-time bins; twenty-bin and raw-input
results are sensitivities, not alternatives chosen by significance.

Strict supports {summary['versions']['Strict']['eligible_10_episodes']} episodes /
{summary['versions']['Strict']['eligible_10_people']} people; Flexible supports
{summary['versions']['Flexible']['eligible_10_episodes']} /
{summary['versions']['Flexible']['eligible_10_people']}. Every episode remains in
both registries with eligibility reasons. Each view receives the same ten model
specifications, complete diagnostics, participant composition and fourteen figure
families. No result is guaranteed to reveal an age/ability association.

```powershell
.venv/Scripts/python.exe -B -m ip8 rq1-temporal-phase5 --config configs/studies/ismini_rq1_temporal.json --output runs/<new-temporal-name>
.venv/Scripts/python.exe -B tools/check_repository.py --output runs/<new-check-name>
```

Code/config/environment/output hashes and exact operational code are preserved.
Review this supplement before further metric families or work on the other RQs.
''',encoding='utf-8')
    return summary
