# Tobias Phase E: participants and experimental structure

Date: 2026-11-06  
Status: **metadata reconstruction completed; all recovered samples receive a conservative interval assignment, including explicit unknowns.**

The VS project contains **33 recorded native IDs with VS01-VS33 metadata codes**, four recorded IDs with PS prefixes, and one unclassified recorded ID. This explains the previously reported 38 recorded VS IDs at the metadata level. All 33 VS-coded candidates have one recording containing all four visualizations. There is one additional partial recording for VS13. This is a well-supported cohort candidate, **not a confirmed final inclusion list or proof of human identity**.

The separate [experimental-structure sidecar](../../derived/experimental_structure/v1/README.md) partitions all **4,711,223 recovered samples** using recording-relative half-open intervals. No gaze files were rewritten, samples filtered or hypotheses tested.

## 1. Work in chronological order

1. Read the relevant thesis passages only: PDF pages 29, 33, 35-36, 42-45 and 47. They document 33 participants, four within-subject environments, cyclic Latin-square ordering, route-learning exposure, questionnaire stages and paper/laptop tasks. Documentary participant counts are not used to force an identity merge.
2. Audited all native participant/recording links and normalized only allowlisted metadata codes, retaining both source project and prefix. This separates VS-coded candidates, PS-coded records and unclassified IDs without equating PS01 with VS01.
3. Read presentation sequences with a strict bounded NRBF List<Guid> reader. It executes no .NET objects. Active sequences contain 14 activities and match the source order file. Found two hidden legacy PS sequences with only 12 activities; retained their actual content rather than assuming they were complete active designs.
4. Linked configured TestElement activity labels to literal URLs and actual WebPage metadata. Built 3,579 page-visit intervals from their rendering-segment envelopes. All start/stop boundaries are independently corroborated by native event records (empirical event codes 512/1024). Reconstructed 11,373 source rendering intervals and 7,206 exhaustive timeline segments.
5. Counted sample coverage using existing Parquet clocks only. Preserved unknown pages and gaps, separated visualization from questionnaire context, and saved sample-index ranges for later joins without copying 4.7 million sample rows.
6. Streamed both reference TSVs to check media context. The first diagnostic compared the wrong metadata layer: raw page media names are placeholders, whereas exports use CRC grouping names. The explicit WebPage -> WebPage_WebPageGroup -> WebPageGroup -> Media foreign-key chain provides the correct comparison. It matches **100% of all 4,543,284 web-interval samples** and **100% of all 4,503,092 classified-activity samples**, without changing any interval boundary. All 167,939 non-web-gap samples have empty export media context.
7. Generated coverage tables, a separate End-instruction audit, diagrams and reproducibility checks. Archived both earlier metadata diagnostics under [attempts](attempts/README.md); neither altered native data or decoder rules.

## 2. Participant and attempt coverage

| Native source | Metadata role | Registered IDs | Recorded IDs | Recordings | Samples | Recordings with all four visualizations |
|---|---|---:|---:|---:|---:|---:|
| PS | pilot_prefixed | 9 | 2 | 2 | 140,735 | 1 |
| PS | unclassified | 7 | 7 | 7 | 143,651 | 6 |
| VS | study_prefixed | 34 | 33 | 34 | 4,311,733 | 33 |
| VS | pilot_prefixed | 4 | 4 | 4 | 96,241 | 4 |
| VS | unclassified | 1 | 1 | 1 | 18,863 | 1 |

The source contains 55 registered PS/VS IDs, 47 recorded project-qualified IDs and 48 recordings. The recorded/native UUID relationship is confirmed. Prefix roles come from explicit stored codes, but their interpretation as final-study or pilot membership remains inferred. The PS project has seven recorded IDs outside the allowlisted code pattern; they remain unclassified. Nine PS recordings do not establish nine distinct pilot people or contradict the thesis's three-person pilot without an inclusion/identity log.

### The 33 VS-coded candidates

[Compact 33-code coverage](cohort_candidate_coverage.csv) and the [coverage matrix](figures/cohort_coverage.png) show each visualization and its two questionnaire activities. Every VS01-VS33 candidate has all four visualization exposures with recovered samples. There are 34 VS-coded recordings across those 33 recorded IDs, of which 33 cover all four visualizations.

- **VS13:** VS-R023 contains a partial RC attempt; VS-R020 contains the complete four-visualization attempt. Both belong to the same native participant ID, so that linkage is confirmed. The partial recording remains preserved; no duplicate exclusion was applied.
- **VS17:** two registered IDs normalize to VS17. VS-P002 has no recording and VS-P012 supplies VS-R022. Their matching normalized code is confirmed metadata; a human identity merge remains unconfirmed and does not affect recorded coverage.
- **VS29:** VS-R033 has all four visualizations, but no captured `Q1A_AnC` or `Q1B_AnC` intervals. It also lacks the recorded End instruction. This establishes missing captured coverage, not that the participant never completed those tasks elsewhere.
- **Unclassified VS ID:** VS-R028 has four visualizations but no captured `Q1B_AC`. Its native ID is retained without assigning it a final-study code.
- The four PS-prefixed IDs inside the VS project are distinct from VS-prefixed IDs even when numeric suffixes coincide. No cross-project person merge is made.

Only a participant log can confirm final inclusion/exclusion and actual human identities. The file [cohort_candidate_coverage.csv](cohort_candidate_coverage.csv) identifies structurally complete attempts for review; it is not an applied analysis filter.

## 3. Configured experimental design

The documented design has four within-subject conditions: **RC** realistic color, **RnC** realistic grayscale, **AC** abstract color and **AnC** abstract grayscale (thesis PDF p.44 / printed p.32). Geometry and route are shared; texture abstraction and color differ. This supports descriptive 2-by-2 factor labels, without prespecifying an inferential model.

| Sequence | Visualization order |
|---|---|
| S-RC | RC → RnC → AC → AnC |
| S-RnC | RnC → AC → AnC → RC |
| S-AC | AC → AnC → RC → RnC |
| S-AnC | AnC → RC → RnC → AC |

Each active sequence contains **Login + 4 × (visualization, Q1A, Q1B) + End = 14 activities**. The TXT header lists only 12 numbered positions, but its rows contain all 14 labels. [Configured-sequence diagram](figures/configured_sequences.png) shows the actual ordering; [sequence table](../../derived/experimental_structure/v1/presentation_sequences.csv) preserves hidden and active metadata separately.

Two hidden PS sequences omit RC and Q1B_AnC and contain 12 activities. **PS-R003 and PS-R005 reference those legacy sequences and actually show only three visualization conditions.** Their observed order agrees with their assigned legacy configuration. This is a source-design difference, not a decoding loss; these recordings must not be assumed to follow the active four-block design. Hidden sequences are not extra experimental conditions. All active sequences match the full source order file.

The thesis describes up to two route passes within four minutes, starting timing after leaving the initial sky view. A page-display interval is **not** proof of active route time, camera viewpoint, one route pass, or strict compliance with that cap. CL3VER loading/initial sky can occur inside a visualization interval. No camera/pass segmentation was invented.

## 4. Actual activities and sample coverage

| Observed interval category | Recovered samples | Share of all recovered samples |
|---|---:|---:|
| questionnaire_A | 1,942,338 | 41.228% |
| questionnaire_B | 591,281 | 12.550% |
| unclassified_cl3ver | 5,035 | 0.107% |
| unclassified_surveymonkey | 35,157 | 0.746% |
| unobserved_transition | 167,939 | 3.565% |
| visualization | 1,969,473 | 41.804% |

Exact configured activities account for **4,503,092 samples (95.582%)**. The remaining **208,131** are explicitly unclassified web pages or intervals with no active observed web page. The `unobserved_transition` category means no web-page interval; it can include instructions or other non-web content and must not be interpreted as no participant activity.

The table retains distinct `visualization`, `questionnaire_A` and `questionnaire_B` categories. A questionnaire associated with RC is **RC task context**, not RC environment-viewing exposure. Later eye-tracking analyses must choose the appropriate activity kind. Q1A/Q1B meanings are preserved as native labels; no per-question identity or scored response is inferred.

All timeline intervals use native DB-relative microseconds and `[start, stop)` boundaries. They cover each recording's entire DB duration without overlaps. Sample index ranges partition the existing recovered samples exactly. Source rendering segments may be split within a page visit; using the full page-visit envelope is justified by matching native start/stop events and the external sample-context check, not arbitrary gap filling.

[End-instruction intervals](end_instruction_intervals.csv) provide a separate non-web layer: 37 VS and nine PS entries explicitly named End. The current TestElement foreign key is present for all 37 VS entries and one PS entry; the other PS entries retain the weaker exact native-label evidence. These intervals were not silently merged into the primary web partition. Login redirects and survey completion pages remain unclassified when they do not exactly match configured URLs.

### Incomplete four-visualization recordings

| Recording | Candidate code | Observed visualization order | Samples |
|---|---|---|---:|
| PS-R005 | PS:PS01 | AC;AnC;RnC | 104610 |
| PS-R003 | unclassified | RnC;AC;AnC | 7727 |
| VS-R023 | VS:VS13 | RC | 26481 |

Other missing questionnaire stages are explicit in the full [activity coverage table](../../derived/experimental_structure/v1/activity_coverage.csv). The detailed [recording table](../../derived/experimental_structure/v1/recording_coverage.csv) separates complete visualizations, complete twelve-activity coverage and sequence-order agreement.

## 5. Sessions and behavioral availability

The metadata supports native recordings/attempts and within-recording activities. The thesis describes one visit with laptop pre/post questionnaires and a paper PT/SOT outside the core eye-tracking route task. No delayed/1W session is documented, and no Ismini-style session structure was transferred.

No scored questionnaire responses, correctness labels, final PT/SOT scores, individual ages or participant-inclusion log were recovered in the structured Tobii tables. Native ParticipantVariable, Question and QuestionSeq tables are empty for PS/VS. Page durations can support **observed dwell timing**, but are not validated per-question reaction times or correct-response efficiency measures. Repeated visits to the same survey URL and CRC grouping do not identify individual questions or answer correctness. The thesis defines outcomes; it does not supply per-person values here.

## 6. Outputs, confidence and next boundary

- [Experimental-structure sidecar and join instructions](../../derived/experimental_structure/v1/README.md), [manifest](../../derived/experimental_structure/v1/manifest.json)
- [Participant-by-condition coverage](../../derived/experimental_structure/v1/participant_coverage.csv), [normalized code groups](../../derived/experimental_structure/v1/candidate_code_coverage.csv), [33-code candidate table](cohort_candidate_coverage.csv)
- [Recording coverage](../../derived/experimental_structure/v1/recording_coverage.csv), [activity coverage](../../derived/experimental_structure/v1/activity_coverage.csv)
- [Page visits](../../derived/experimental_structure/v1/webpage_visits.csv), [source rendering intervals](../../derived/experimental_structure/v1/media_segments.csv), [typed activity intervals](../../derived/experimental_structure/v1/activity_intervals.parquet)
- [Sequence diagram](figures/configured_sequences.png) ([SVG](figures/configured_sequences.svg), [PDF](figures/configured_sequences.pdf)); [candidate coverage matrix](figures/cohort_coverage.png) ([SVG](figures/cohort_coverage.svg), [PDF](figures/cohort_coverage.pdf))
- [Context validation](context_validation.json), [per-recording context checks](export_context_validation.csv), [verification](verification.json)

Confirmed: native UUID linkage, stored code text, configured active orders, exact URL activity mappings, DB/event boundaries, recovered sample-index assignments and export CRC context. Inferred: prefix-based cohort role and candidate final-study membership. Unresolved: final inclusion log, cross-project human linkage, some webpage roles, question scores, active navigation/pass timing and external visit/session identity. No quality thresholds or PS exclusions were applied.

Phase E is complete with these explicit uncertainty boundaries. Phase F quality/EDA has not begun. It can now use the interval sidecar to distinguish environment viewing from questionnaire viewing, keeping PS and metadata-defined VS groups separate and reviewing the VS13/VS29 cases before choosing an analysis cohort.

Reproduction commands are in [scripts/structure/README.md](../../scripts/structure/README.md). Original data, recovered core Parquet and all Ismini files remain unchanged.
