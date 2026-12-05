# Eye-tracking data quality and exploratory analysis

Step 12  
Date: 2026-10-30

## 1. Executive summary

All **249 database-valid recordings and 114,750,095 samples** were assessed in streaming batches. The 15 invalid-flag recordings (2,090 samples) were assessed separately. No source values, recovery artifacts or participant assignments were changed.

There are **86,224,920 samples (75.14%) with at least one code-0 eye and finite gaze XY**; **85,615,708 (74.61%) also have an eligible eye on the active display**. The latter is a useful availability estimate for on-screen analyses, not a guarantee of calibration accuracy or a finalized inclusion policy. Both-eye code-0 gaze is available in 71.91% of samples.

Sampling is close to 300 Hz with no duplicate or reversed within-recording timestamps. Tracking availability, not sampling cadence, is the principal limitation. Its distribution varies by person, phase and video style. During the learning videos, code-0 gaze availability is **80.99% Abstract, 64.94% Mixed and 53.96% Realistic**. This difference must be investigated before comparing gaze features across styles. It is not evidence of a cognitive or causal effect.

![Dataset quality overview](figures/01_quality_overview.png)

[Vector SVG](figures/01_quality_overview.svg) / [PDF](figures/01_quality_overview.pdf). All plots use real data and state their analytical unit.

## 2. Overall quantitative statistics and definitions

Primary gaze availability means **eye validity code 0 AND finite X and Y**. It describes confident eye identification plus numeric availability. It does not establish that the coordinates are on screen, accurate, or suitable for a particular feature. Code-4 measurements are not used even when numeric. Code-1/2/3 identification uncertainty is recorded separately; alternate availability definitions are sensitivity summaries, not cleaning rules. Full definitions, denominators, coordinate transforms and external documentation are in [methods](methods.md).

| Measure | Count / value | Denominator or interpretation |
|---|---:|---|
| Valid-flag samples | 114,750,095 | All 249 valid-flag recordings |
| Sum of observed recording spans | 106.236 h | Sum of last minus first relative timestamp; no inter-recording time |
| At least one code-0 finite gaze | 86,224,920 / 75.14% | All valid-flag samples |
| Both code-0 finite gazes | 82,512,344 / 71.91% | All valid-flag samples |
| Left-only / right-only code-0 gaze | 1,714,834 / 1,997,742 | Source rows with only one confidently identified finite gaze |
| Neither eye found, pair (4,4) | 24,312,057 / 21.19% | All valid-flag samples |
| Uncertain identity pairs (1,3), (3,1), (2,2) | 4,213,118 / 3.67% | Not two independently identified eyes |
| At least one code-0 or code-1 finite gaze | 89,690,155 / 78.16% | Sensitivity definition only |
| Export-compatible finite gaze, codes 0–3 | 90,438,038 / 78.81% | More permissive than confidently identified gaze |
| At least one code-0 gaze on display | 85,615,708 / 74.61% | Continuous display bounds [0,1] in both dimensions |
| Route-movie samples | 13,065,341 | 487 verified intervals; 11.39% of all samples |
| Other recorded-activity samples | 101,684,754 | Instructions, questionnaires and other activity, without forcing a task label |

All six raw measurement columns have **zero Arrow nulls, NaNs or infinities**. Nevertheless, code 4 occurs with numeric gaze in 26,309,799 left-eye and 26,026,891 right-eye observations. Therefore, finite-value checks alone would substantially overstate availability. Numeric zero is not automatically considered missing.

Dividing the on-screen eligible sample count by 300 gives **79.27 sample-equivalent hours**. This is not a measured continuous period of usable gaze: eligible samples are fragmented, and code 0 plus display bounds does not validate calibration.

The invalid-flag subset contains 68.42% code-0 finite gaze but only 6.916 seconds of summed observed spans. These short attempts are not silently included in the primary percentages, figures or study-participant summaries. See [invalid-recording table](invalid_recording_quality.csv).

## 3. Candidate-person and recording-level findings

The valid recordings represent **243 native participant IDs, 81 candidate study-person codes and three unclassified identities**. The latter are kept separate, not counted as confirmed additional study participants. Across the 81 codes, pooled code-0 availability has a median of **79.96%**, IQR **66.70–87.77%**, and range **23.43–98.98%**. Each candidate person gets one vote in this distribution, while that person's percentage pools their recovered samples.

The five lowest pooled candidate-person values are shown for review, **not exclusion**:

| Code | Samples | Code-0 gaze available | Code-0 gaze on display |
|---|---:|---:|---:|
| O38 | 1,247,008 | 23.43% | 23.34% |
| O20 | 1,345,430 | 30.47% | 30.01% |
| Y03 | 1,576,246 | 41.56% | 41.50% |
| O01 | 2,005,021 | 42.22% | 41.92% |
| O03 | 1,653,235 | 43.63% | 43.41% |

These values can mix different tasks and durations. Inspect video-specific and phase-specific coverage before interpreting a low whole-recording score as poor route-learning data. Conversely, whole-recording averages can hide a poor movie segment. The original `Recording.Valid` flag certifies neither tracking quality nor complete study participation; existing short repeated attempts remain included and labelled.

Recording spans have median **25.25 min**, IQR **21.21–28.81 min**, and range **2.143 s–57.52 min**. The short tail includes test/unclassified recordings and repeated attempts. Original database `DataQuality` values are compared descriptively with measured availability in Figure 1; their formulas are not assumed equivalent.

[All-code phase-quality matrix](figures/02_participant_phase_quality.png): [SVG](figures/02_participant_phase_quality.svg) / [PDF](figures/02_participant_phase_quality.pdf). Grey is a missing directly mapped phase, not zero quality. O08/Part1 remains unresolved and U02 is displayed separately; O09/O35 have no mapped 1W. Y/O cohort meanings and biological identity linkage remain provisional.

Primary tables: [249 valid recordings](valid_recording_quality.csv), [81 candidate people](candidate_participant_quality.csv), [three unclassified identities](unclassified_participant_quality.csv), [243 native IDs](valid_native_participant_quality.csv), [person-by-phase](valid_participant_phase_quality.csv). The general `recording_quality.csv` / Parquet also retain the invalid-flag rows with explicit flags; use the valid-only table for the primary population.

## 4. Sampling and temporal characteristics

Across **114,749,846 within-recording intervals**, both clocks are strictly increasing: zero duplicates and zero reversals. Three valid recordings begin slightly before relative time zero, consistent with the previously retained boundary warnings; they were not shifted.

The median recording-level effective frequency `(N-1)/(last-first)` is **300.0496 Hz**, IQR **300.0486–300.0514 Hz**, range **299.2157–300.0645 Hz**. Nominal 300 Hz means one sample every 3.333 ms. The pooled interval median is **3.348 ms**, IQR **3.327–3.359 ms**, with 1st–99th percentiles **3.243–3.375 ms**. The reciprocal of the median interval is not the effective rate; the observed interval distribution is asymmetric. This checks internal cadence, not external clock calibration.

Only **six intervals exceed 5 ms**, across six recordings. Four exceed one second; the longest is **3.874677 s**. Both clocks identify the same six affected recordings. A 5-ms marker is approximately 1.5 nominal periods and is an audit convention, not a data exclusion threshold or an exact count of missing samples.

| Recording label | Largest relative-clock interval (ms) |
|---|---:|
| O25 / Part2 | 3853.169 |
| O24 / 1W | 3837.446 |
| Y09 / Part1 | 3874.677 |
| Y10 / Part2 | 3591.673 |
| O39 / 1W | 39.962 |
| O19 / Part1 | 39.994 |

[Sampling figure](figures/03_sampling_and_timing.png): [SVG](figures/03_sampling_and_timing.svg) / [PDF](figures/03_sampling_and_timing.pdf).

There are **1,386,179 consecutive no-code-0 runs**. Their median duration is **13.31 ms**, IQR **6.68–29.94 ms**, 95th percentile **179.97 ms**, 99th percentile **833.24 ms**, and maximum **1058.99 s**. Counts at least 100 ms, 500 ms, 1 s and 5 s are respectively **123,817, 24,414, 11,512, 1,613**. A run joins consecutive unavailable source rows within a recording; estimated duration includes one recording-median sample period. A timestamp interruption can lie inside a run. These runs are **not classified as blinks**, and long runs may overlap off-screen or paper activities with unverified boundaries.

[Missing-data patterns](figures/06_missing_data_patterns.png): [SVG](figures/06_missing_data_patterns.svg) / [PDF](figures/06_missing_data_patterns.pdf). Time courses use five-second aggregates of actual source samples, not interpolation.

## 5. Pupil and gaze distributions

Pupil availability here requires code 0, a finite diameter and diameter greater than zero. Under code 0, no nonpositive or nonfinite pupil measurements were found. The following distributions include every eligible per-eye measurement; the binned median and quartiles have 0.01-mm resolution and a maximum bin-centre approximation of 0.005 mm.

| Eye | Positive code-0 pupils | % of all sample rows | Exact observed range (mm) | Binned median (mm) | Binned IQR (mm) |
|---|---:|---:|---|---:|---|
| Left | 84,227,178 | 73.40% | 1.004–7.972 | 3.665 | 3.225–4.115 |
| Right | 84,510,086 | 73.65% | 1.111–8.191 | 3.635 | 3.225–4.065 |

No code-0 positive pupil is below 1 mm or above 10 mm. These broad descriptive audit bands are **not a physiological acceptance standard** and do not certify pupil accuracy. Optical properties, luminance, head position, age and selection from tracking loss can affect raw pupil measurements. No baseline correction, blink interpolation or cognitive-load interpretation was performed.

Gaze distributions use the original millimeter measurements, transformed analytically to continuous active-display fractions with recording-specific geometry. Left/right code-0 gaze is outside the active display in **1.63% / 1.01%** of each eye's eligible observations. Off-screen gaze is distinct from an unavailable eye and is not automatically a decoding failure.

There are also 3,580 left and 4,319 right code-0 observations beyond the broad normalized bounds [-1,2]. A bounded follow-up found **one extreme right-eye sample in O36/1W**, with normalized X equal to -2,097,152 despite code 0. Its cause is an unresolved artifact/sentinel hypothesis; it is already outside display bounds and was not corrected or deleted. This demonstrates why code 0 plus finiteness alone is insufficient as a final spatial-validity rule. See [extreme-coordinate audit](extreme_coordinate_audit.json).

[Pupil/gaze distributions and spatial densities](figures/04_measurement_distributions.png): [SVG](figures/04_measurement_distributions.svg) / [PDF](figures/04_measurement_distributions.pdf). Density maps pool eligible on-screen **per-eye observations**, not independent participants or fixations. Arithmetic gaze means can be distorted by extreme values; robust distributions and explicit bounds are preferable for inspection.

[Illustrative real trajectories and pupil series](figures/07_real_gaze_examples.png): [SVG](figures/07_real_gaze_examples.svg) / [PDF](figures/07_real_gaze_examples.pdf). The three windows are the first movie of the lowest, middle and highest whole-recording availability among 161 strict-mapped complete movie blocks. They are intentionally selected examples, not an unbiased population sample. Trajectories show three seconds; pupil curves use 100-ms means; eye availability uses one-second bins. All underlying samples are real and source indices are retained in the small example files. No fixation or saccade detector was run.

## 6. Experimental phases, conditions and routes

| Phase | Valid recordings | Samples | Any code-0 finite gaze | Both code-0 gazes | Any code-0 gaze on display |
|---|---:|---:|---:|---:|---:|
| Part1 | 88 | 40,592,594 | 72.05% | 68.70% | 71.45% |
| Part2 | 82 | 39,778,965 | 72.82% | 69.45% | 72.33% |
| 1W | 79 | 34,378,536 | 81.48% | 78.53% | 80.98% |

These are sample-weighted descriptive rates, including unclassified valid recordings in the global phase counts. Candidate-person phase plots instead use 80/81/79 codes and give each person one summary. The larger 1W availability must not be interpreted as a memory effect because tasks, stimuli, duration and missingness differ.

| Movie style | Samples | Any code-0 gaze | Neither eye found (4,4) | Export-compatible gaze, codes 0–3 |
|---|---:|---:|---:|---:|
| Abstract (A) | 4,347,407 | 80.99% | 16.73% | 83.27% |
| Mixed (M) | 4,357,968 | 64.94% | 32.22% | 67.78% |
| Realistic (R) | 4,359,966 | 53.96% | 43.24% | 56.76% |

The style difference persists under the more permissive export-compatible definition and is mainly associated with the (4,4) rate, not just ambiguous left/right identification. Its cause is unresolved. Rendered luminance and other stimulus/device factors are plausible hypotheses, not established explanations. Available pupil/gaze distributions are conditional on successful tracking, so unequal losses can bias comparisons.

Route-level code-0 availability is **68.69% for P1** and **64.53% for P2**. Movie-only availability overall is **66.62%**, versus **76.24%** during other recorded activity. That other activity is preserved. The previously extracted questionnaire page spans are not validated contiguous trial boundaries; no questionnaire-specific quality claims are made.

[Experimental-quality figure](figures/05_experimental_quality.png): [SVG](figures/05_experimental_quality.svg) / [PDF](figures/05_experimental_quality.pdf). Paired style/route panels use the **same 80 complete-six-video candidate codes**, pool each person's two routes per style, and do not treat samples or repeated recordings as independent observations. No inferential group tests were performed. The complete tables retain all available data: [phase](valid_phase_quality.csv), [condition/route/stimulus](stimulus_quality.csv), [person-condition](participant_condition_quality.csv), [487 individual movie intervals](movie_interval_quality.csv).

## 7. Anomalies, limitations and unresolved cases

- No unexpected Arrow nulls, invalid flag-word encodings, broken sample indices, ambiguous movie assignments, duplicate/reversed timestamps, or interval sample-count mismatches were found in the assessed columns.
- The six timestamp-gap cases, negative initial timestamps and extreme coordinates remain explicit in the [recording anomaly ledger](recording_anomaly_ledger.csv). Expanded coordinate bounds and short-recording flags are descriptive audit markers, not rejection thresholds. A single extremely large coordinate has additional bounded evidence.
- Participant identity remains the Step 10/11 candidate mapping: no O08/U02 merge, no reassignment of Y/O, and no removal of O15/O38 repeated attempts. All 15 invalid-flag recordings remain separate. A missing phase is not a zero-quality phase.
- Database validity, availability, spatial plausibility and calibration accuracy are distinct. Calibration accuracy/precision cannot be established from the recovered sample measurements alone; original validation results or a known-target task would be needed.
- The 4–13-day scheduling range, approximately 89-second local videos versus published 100 seconds, and task-specific recall stages remain the Step 11 reconstruction limitations. They were not reinterpreted to fit quality results.

## 8. Implications and reproducibility

The dataset contains substantial recoverable on-screen gaze, with near-300-Hz internal cadence. It supports further work on bounded task segments, but **a single whole-recording score is insufficient for selecting participants or comparing conditions**. Before deriving eye-movement features, define the relevant task interval, coordinate bounds, eye-selection/validity policy, and handling of short losses. Examine sensitivity to strict code 0 versus code 0/1, binocular versus monocular data, and participant/stimulus-level loss. Set any later inclusion threshold with a stated feature-specific rationale; no recordings were automatically excluded here.

Style-related missingness is an explicit obstacle to naive A/M/R comparisons. Pupil analyses additionally require luminance and baseline considerations. Any future statistical or predictive analysis must respect repeated measures and group recordings by confirmed human identity. Quality checks do not solve the missing behavioral-outcome linkage or cohort-code confirmation.

The full scan used 65,536-row batches and read only core QC columns. Exact counts, source-index checks, timestamp histograms and episode lengths use all relevant samples. Measurement distributions use fixed bins from all eligible values; their bin resolution is documented. Only three illustrative movie windows and the one flagged extreme-coordinate recording were subsequently reread. Figures regenerate from saved aggregates without repeating the full scan.

[Scan manifest](scan_manifest.json) records source metadata hashes, sample-file sizes/modification times, producer hash and integrity checks. All original and recovered inputs remain unchanged. [Reproduction README](README.md), [methods](methods.md), and [summary JSON](summary.json) describe the deliverables and commands. No modeling, inferential comparisons, automatic cleaning, or event classification was performed.
