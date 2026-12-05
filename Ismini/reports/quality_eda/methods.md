# Quality metrics: definitions, units and denominators

Step 12  
Date: 2026-10-30

## Source interpretation before measurement

The recovered [core dictionary](../../derived/tgd_core/v0.1/data_dictionary.md) and [cross-recording validation](../tgd_cross_recording_findings.md) establish the empirical fields and export masking. Originals retain float32 values even under invalid tracking flags. The source layout/mapping is not changed by this analysis.

The Tobii-authored Studio 3.4.5 manual, a neighboring version of the recorded 3.4.6, describes validity as confidence in eye identification: 0 is confident, 4 means not found, and the intermediate combinations represent uncertain assignment of a single observed eye. It also distinguishes bottom-left-origin ADCS millimeters from top-left-origin display pixels. These conventions support the interpretation, while the actual field mapping is established by our export comparisons. [Tobii manual, §§10.10.1 and 10.10.9.1, publisher-authored mirror](https://doczz.net/doc/3029088/tobii-studio-user-s-manual).

## Populations and analytical units

- Primary population: all 249 `Recording.Valid=1` files, 114,750,095 source rows. The 15 `Valid=0` files and their 2,090 rows are a separate `invalid_flag` scope, even if some gaze is available.
- A recording is a file, not a person. `participant_id` is an exact database identity; `analysis_person` is the existing candidate O/Y code or a separate unresolved alias. No study identities are merged or repaired here. U01/U02/U03 remain distinct from the 81 candidate codes.
- Whole-dataset, phase, route and style rates pool sample counts; long recordings contribute more samples. Candidate-person rates pool that person's available recordings. Their ECDFs and boxplots then give each candidate person one summary, not one vote per sample. These are descriptive distributions without standard errors, hypothesis tests or independent-sample claims.
- Paired style/route figures use the same 80 candidate codes with all six videos. Main aggregate tables retain all observed intervals, including the unclassified examples. This is a documented display subset, not a dataset exclusion.

## Per-row states

For an eye, `finite_gaze = isfinite(X) AND isfinite(Y)`.

| Metric | Rule | Percentage denominator |
|---|---|---|
| Primary per-eye gaze | validity 0 and finite gaze | All source rows in that scope |
| Primary any/both gaze | logical OR / AND across the two primary eye states | All source rows |
| Left/right only | one primary eye state true, the other false | All source rows |
| No code-0 gaze | neither primary state true | All source rows |
| Uncertain identity | pair (1,3), (3,1), or (2,2) | All source rows; never called binocular tracking |
| Neither eye found | pair (4,4) | All source rows |
| Sensitivity, codes 0/1 | at least one finite eye with validity <=1 | All source rows; not an applied cleaning policy |
| Export-compatible gaze | at least one finite eye with validity <4 | All source rows; reflects the permissive export missingness convention |
| Positive code-0 pupil | validity 0, finite pupil, pupil >0 | All source rows, separately for each eye |
| Pupil relative to code-0 eye flags | positive code-0 pupil count | Rows with that eye's validity exactly 0 |
| Per-eye off-screen fraction | primary gaze outside active-display bounds | That eye's finite code-0 gaze count |
| Any on-screen gaze | at least one primary eye inside active-display bounds | All source rows |

All raw NaN, infinity and zero counts are separate. Arrow nulls are checked independently and would stop the current core scan because none are expected in these columns. Numeric zero is not treated as automatically missing. A native numeric value under code 4 is retained but not interpreted as a successful measurement. Finite code-0 coordinates can still be implausible; the extra spatial metrics and extreme-coordinate audit make this explicit.

The pupil bands below 1 mm and above 10 mm are broad descriptive audit bins. They are not a physiological validity standard, are not used for exclusion, and do not validate pupil calibration. Only nonpositive or nonfinite values are unavailable under the positive-diameter definition. The analysis does not interpolate, smooth, baseline-correct or replace original measurements.

## Coordinates and stimuli

For each recording, use its own `tracking_width_mm`, `tracking_height_mm`, `display_width_px` and `display_height_px`:

```text
x_norm = x_mm / tracking_width_mm
y_norm_from_top = 1 - y_mm / tracking_height_mm
x_display_continuous = x_norm * display_width_px
y_display_continuous = y_norm_from_top * display_height_px
```

The continuous active display is `[0,1] x [0,1]`, including its boundary. This is a geometric calculation, not exact reproduction of Studio integer-pixel rounding. The original millimeter data stay unchanged. Values beyond `[-1,2]` are counted as a broad spatial audit marker; that arbitrary expanded rectangle is explicitly descriptive and never used as an inclusion threshold. The million-display-unit follow-up selects an exceptional case from saved extrema and does not change this definition.

The 487 existing movie intervals are matched with `start_us <= recording_time_us < stop_us`. Every resulting sample count is reconciled with frozen recovery metadata. Overlapping/ambiguous movie assignments would stop this run; none occurred. The reconstructed six AVI identities supply route and style, with the Step 11 evidence retained. Actual test/media chronology, rather than participant tag order, determines exposure.

The full media rectangle is tested independently after continuous display projection. Here the movie rectangle is (-320,-180) to (1600,900), larger than the declared 1280x720 active display. Therefore, membership in the full movie rectangle is not identical to membership in the visible display. These geometric labels are not AOIs.

Other recorded activity is the exact additive complement of the verified route movies. A null movie label does not mean missing gaze or irrelevant activity. Existing questionnaire first/last page spans are not validated contiguous trial intervals; no questionnaire-specific segmentation or quality calculation is asserted.

## Time, cadence and unavailable runs

- Both native clocks are int64 microseconds. Relative time is used directly, without shifting the first row to zero. No UTC/Unix epoch is inferred for the tracker clock.
- Intervals are timestamp differences between consecutive rows of the same recording, including batch boundaries. No interval bridges recordings. Positive-interval quantiles are exact weighted order statistics with linear interpolation. Nonpositive intervals are counted separately; none occurred.
- Recording span is `(last_timestamp-first_timestamp)/1e6`; its sum across recordings is accumulated observed time, including interruptions. Effective frequency is `(N-1)/span_s`. Instantaneous interval medians need not invert to that frequency.
- Five milliseconds, ten milliseconds, 100 ms and one second are reported interruption markers. Five milliseconds is approximately 1.5 nominal 300-Hz periods. These are audit conventions, not a filter, blink threshold, or exact inferred lost-sample count.
- Unavailable runs join consecutive source rows with the specified unavailable state, within a recording and across batch boundaries. Separate definitions cover no code-0 gaze, (4,4), and the individual eyes lacking code-0 gaze.
- Run duration is `last_time-first_time+median_positive_interval_of_this_recording`. The half-microsecond histogram preserves an optional .5-us median exactly. One-row runs therefore have approximately one sample period. A timestamp interruption can occur inside an observed run; its span does not prove continuous physiological absence throughout the gap. Left/right censoring at recording boundaries is not corrected. These are not identified blinks.
- One-second saved bins count actual source rows and eligible rows. Five-second examples regroup these counts without imputing unrecorded samples. A percentage denominator is the observed source-row count, not an assumed 300 samples/second.
- Sample-equivalent hours equal an eligible sample count divided by 300 and 3600. They are explicitly nominal, not continuous usable durations or an additional measurement of frequency.

## Exact and binned statistics

All availability counts, flags, source sample counts, interval counts, raw extrema and timestamp/run histograms use all relevant samples. Means and population standard deviations accumulate all eligible observations with float64 arithmetic; no random measurement sample is used. Availability rates and across-recording/person quantiles are exact apart from ordinary floating-point arithmetic.

Pupil histograms use 0.01-mm bins on [0,12), with explicit underflow/overflow. Normalized gaze histograms use 0.005-unit bins on [-1,2), likewise with tails. Bin-centre quantiles interpolate weighted histogram counts and have an approximation of at most half a bin when neither quantile interpolation endpoint lies in an overflow bin. A quantile in an unbounded tail is left unavailable, not silently clipped. Raw min/max remain exact for directly aggregated populations. Non-movie extrema are left blank because subtracting movie statistics cannot recover extrema; their counts, moments and histogram differences remain defined.

Spatial maps use all eligible on-screen per-eye observations in 80x45 bins, with a logarithmic color scale. They pool eyes, not independent people, and are not fixation maps. Measurement plots show a labeled central range while retaining tails in tables. Histogram normalization uses all eligible observations, including the tails.

Boxplots show the median and interquartile box, with the conventional 1.5-IQR whiskers and points beyond them still displayed. This graphical convention does not define an exclusion threshold. Matrix cells display rounded whole percentages; machine-readable tables retain their numerical precision. Colors denote the explicitly labelled provisional groups or plot series, not inferred clinical status.

Three bounded example windows were selected deterministically from complete, strict-mapped movie recordings by minimum, lower-middle and maximum recording-level code-0 availability. The first movie of each was reread and saved in a small NPZ. Displayed paths use the first three seconds with unavailable points replaced by plotting gaps. Pupil means use all eligible source values in non-overlapping 100-ms bins. Examples are deliberately illustrative, not an unbiased sample. No fixation, saccade, scanpath-event, blink classifier or synthetic final data was produced.
