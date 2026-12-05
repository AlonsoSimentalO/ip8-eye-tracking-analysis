# Experimental reconstruction and recovered-data coverage

Step 11  
Date: 2026-10-30

The metadata supports **two learning-and-memory blocks during the initial visit, followed by a separate recall visit without re-viewing the learning videos**. `Part1` and `Part2` are software blocks, not separate recall stages. The 26 tests are presentation variants, not 26 cognitive tasks or scientific conditions.

This report supersedes the tentative interpretations in Step 02. Source data, recovered samples, and participant assignments were not changed. All participant counts below use the existing **candidate**, code-based identity mapping and database-valid recordings, unless stated otherwise.

## 1. Protocol and its correspondence to the recordings

The [thesis](../../Research&Management/Sources/lokka2020_PhD.pdf) synopsis describes 81 participants, 42 younger and 39 older adults, two routes in three visualization styles, and visits separated by approximately a week. Each initial video is followed by memory questions. A break separates two sets of three videos; after all six videos come additional tasks and paper-map sketching. The follow-up repeats memory tasks without the videos and includes standardized tests. The task families include scene recognition, orientation/turn-count questions, turn-by-turn and start/end recognition, route identification, and paper sketching. Some tasks appear only at particular recall stages. Sources: thesis §§3.4–3.6.1, printed pp.25–30, PDF pp.37–42.

| Native phase | Confirmed metadata | Interpretation and confidence |
|---|---|---|
| Part1 | Scenario instruction; three alternating-route movie elements, each followed by a route-specific survey; a break element in 5 of 12 definitions. All linked Part1/Part2 creation-date pairs are on the same calendar day. | First initial-visit learning/memory block: strongly supported by instructions, chronology and protocol. |
| Part2 | Welcome instruction; three complementary movies and surveys; `Overall Final Q`; end instruction. All 81 full candidate blocks have the final-survey page title. | Second initial-visit block, including later questions: strongly supported. It still includes encoding and immediate recall. |
| 1W | `Overall Final Q 1W` plus `MRT` or `MRT-DE`; no learning-movie elements or actual learning-movie intervals. Follow-up survey and MRT target URLs occur in all 79 recordings. | Delayed visit: strongly supported by definitions, page identities, chronology and protocol. Navigation does not prove test completion or recover cognitive scores. |

**The one-hour recall stage needs a separate distinction.** Publication I explicitly describes Stage 1 immediately after learning, Stage 2 approximately an hour later, and Stage 3 a week later (PDF p.90, journal p.140). Its sample is the **42 younger participants**, not a separate 81-person sample (PDF p.91, journal p.141). Stage 2 follows all six videos and includes visual recognition and paper-map drawing (PDF pp.92–93, journal pp.142–143). The plausible software location of its on-screen component is the final questionnaire within Part2; this is an **inference**, not a verified question-by-question mapping. Paper sketching has no established gaze boundary. The synopsis and Publications II/III emphasize two recall stages instead. We must preserve these task-specific definitions rather than equating Part1/Part2/1W with Stages 1/2/3.

## 2. Routes, styles, and the 26 tests

The six original movies are `P1A`, `P1M`, `P1R`, `P2A`, `P2M`, `P2R`. The same route token has the corresponding three renderings. **A = Abstract, M = Mixed, R = Realistic is corroborated by stimulus content**, rather than inferred only from initials: A is untextured grayscale, M combines grayscale buildings with selected textured landmarks and road surfaces, and R is photo-textured. Compare [six actual stimulus frames](stimulus_reference_frames.png) with [the thesis's labelled Figure 2](thesis_figure2_reference.png), printed p.5 / PDF p.17, and §§3.5.2–3.6. The correspondence is supported by visual evidence and protocol; an independent author-supplied filename dictionary is still absent. P1/P2 distinguish the two native route paths; correspondence to a geographic map or external route numbering has not been reconstructed.

Variants 01/02 use the style rotation A–M–R, 03/04 use M–R–A, and 05/06 use R–A–M. Odd/even variants reverse the starting route; Part2 complements Part1. This matches a three-style Latin-square rotation crossed with two route starts. These are three cyclic rotations, not all six permutations of styles. DE/EN definitions have matching movie orders and German/English instruction text, consistent with the thesis's language options. `Recording.CounterBalanceIndex` is **0 for all 264 recordings**, so it cannot recover this assignment; use the actual TestId and media chronology.

Functions: **L1** = scenario, three learning movies and their memory surveys, optional break. **L2** = three remaining movies and surveys, final questionnaire, end. **F** = follow-up final questionnaire plus MRT-labelled web element. Counts include short attempts; codes count only strict candidate mappings, so a test's valid recordings can exceed its code count.

| Actual test label | Function | Movie order | Valid recordings | Invalid attempts | Candidate codes |
|---|---|---|---:|---:|---:|
| 01-Part1-DE | L1 | P1A > P2M > P1R | 9 | 7 | 3 |
| 01-Part2-DE | L2 | P2A > P1M > P2R | 4 | 0 | 4 |
| 01-Part2-EN | L2 | P2A > P1M > P2R | 12 | 0 | 12 |
| 01Part1-EN | L1 | P1A > P2M > P1R | 12 | 0 | 11 |
| 02-Part1-DE | L1 | P2A > P1M > P2R | 7 | 2 | 7 |
| 02-Part1-EN | L1 | P2A > P1M > P2R | 7 | 0 | 7 |
| 02-Part2-DE | L2 | P1A > P2M > P1R | 7 | 3 | 7 |
| 02-Part2-EN | L2 | P1A > P2M > P1R | 7 | 0 | 7 |
| 03-Part1-DE | L1 | P1M > P2R > P1A | 7 | 2 | 7 |
| 03-Part2-DE | L2 | P2M > P1R > P2A | 7 | 0 | 7 |
| 03-Part2-EN | L2 | P2M > P1R > P2A | 7 | 0 | 7 |
| 03-part1-EN | L1 | P1M > P2R > P1A | 8 | 0 | 8 |
| 04-Part1-DE | L1 | P2M > P1R > P2A | 5 | 0 | 5 |
| 04-Part1-EN | L1 | P2M > P1R > P2A | 6 | 0 | 6 |
| 04-Part2-DE | L2 | P1M > P2R > P1A | 5 | 0 | 5 |
| 04-Part2-EN | L2 | P1M > P2R > P1A | 6 | 0 | 6 |
| 05-Part1-DE | L1 | P1R > P2A > P1M | 5 | 0 | 5 |
| 05-Part1-EN | L1 | P1R > P2A > P1M | 8 | 1 | 8 |
| 05-Part2-DE | L2 | P2R > P1A > P2M | 5 | 0 | 5 |
| 05-Part2-EN | L2 | P2R > P1A > P2M | 8 | 0 | 8 |
| 06-Part1-DE | L1 | P2R > P1A > P2M | 7 | 0 | 7 |
| 06-Part1-EN | L1 | P2R > P1A > P2M | 7 | 0 | 7 |
| 06-Part2-DE | L2 | P1R > P2A > P1M | 7 | 0 | 7 |
| 06-Part2-EN | L2 | P1R > P2A > P1M | 7 | 0 | 7 |
| 1W-DE | F | None | 33 | 0 | 33 |
| 1W-EN | F | None | 46 | 0 | 46 |

The full [definition CSV](test_definitions.csv) includes TestIds. [Element-level evidence](metadata_evidence.json) distinguishes instruction, movie and questionnaire elements. A survey contains multiple cognitive tasks; its label alone cannot locate each question or establish recorded outcomes. Appendix printed p.127 / PDF p.139 explicitly labels an example questionnaire `P1M` and introduces scene recognition, corroborating the token-to-memory-survey link.

## 3. Participant and stimulus coverage

| Prefix | Candidate codes | Part1 | Part2 | 1W | All phases |
|---|---:|---:|---:|---:|---:|
| Y | 42 | 42 | 42 | 42 | 42 |
| O | 39 | 38 | 39 | 37 | 36 |
| Total | 81 | 80 | 81 | 79 | 78 |

There are 88/82/79 database-valid recordings across the three phases. Of these, 242 recordings link to the 81 candidate codes and seven to unclassified native identities. The strict codes represent 240 distinct native participant IDs: 78 codes have three IDs and three have two. These IDs are **not necessarily in one-to-one correspondence with phases**: O38's short Part2 attempt reuses its Part1 ID. The tag suffix is A in all 163 strict initial-block recordings and B in 78/79 follow-ups; Y19's follow-up retains A. This supports visit-related conventions while showing they are imperfect. Exact UUID links are confirmed; cross-ID human identity and Y/younger, O/older interpretation remain inferred without a codebook or participant log.

| Stimulus | Strict candidate codes | Presentations | Recovered samples in linked intervals |
|---|---:|---:|---:|
| P1A | 80 | 80 | 2,155,094 |
| P1M | 81 | 81 | 2,189,568 |
| P1R | 80 | 80 | 2,150,992 |
| P2A | 81 | 81 | 2,164,876 |
| P2M | 80 | 80 | 2,141,647 |
| P2R | 81 | 81 | 2,182,105 |

**All 81 codes have both route tokens and all three style tokens somewhere; only 80 have every route-by-style combination.** O08 lacks directly mapped Part1, hence lacks P1A/P2M/P1R. U02 has precisely those three videos but remains unassigned. Therefore the earlier 81-code marginal condition coverage must not be interpreted as 81 complete six-video datasets. Presence is not a gaze-quality or behavioral-completion criterion.

The [81-row phase/route/style table](participant_phase_route_condition.csv) also lists actual tests per phase. [Long-format phase-by-stimulus coverage](participant_phase_stimulus_long.csv), [recording linkage](recording_linkage.csv), and [movie intervals](movie_intervals.csv) provide exact pseudonymized keys. Parquet paths in the linkage CSV are relative to `derived/tgd_core/v0.1/`.

## 4. Exceptions and discrepancies

- **Missing/unresolved phases:** O08 Part1 is unassigned; O09 and O35 have no directly mapped 1W recording. U02/P0208 has a mixed-prefix YO08 label, a complete Part1 block and the matching order variant for O08. This remains a possible correction, not an applied identity merge. U01/P0070 and U03/P0221 have test-labelled identities; their status as actual study participants is unconfirmed. U01 includes a single partial P1A presentation. See the [Step 10 exception audit](../participant_coverage_findings.md).
- **Repeated attempts:** O15 has an additional 2,452-sample Part1 attempt; O38 has an additional 2,732-sample Part2 attempt. Neither contains a learning-video interval. They are retained, not counted as extra video exposures or independent people. Source hashes differ. All 15 invalid-flag recordings are still retained separately and have no route-movie intervals.
- **Order-label disagreement:** Y15's tag order component is 03 but both actual initial tests use variant 01; recorded movie sequences agree with variant 01. O38's short Part2 attempt uses variant 01 although its tag indicates 02. Do not infer actual exposure order from the participant tag. The main O38 blocks agree with variant 02. No source mapping was repaired.
- **Follow-up scheduling:** `Recording.CreationDate`, parsed as timezone-unspecified ISO-like local timestamps, places 67/79 follow-up codes 6–8 calendar days after Part2 and 12 outside that range: 4 days (3), 5 (6), 9 (1), 10 (1), 13 (1). Outlying codes: O04/O21/O24/O27/O28/O38, Y15/Y16/Y17/Y36/Y41/Y42. These are metadata date differences, not independently verified appointment dates. All 82 Part1/Part2 pairs, including repeated attempts, share a calendar date. One O38 short-attempt pair has reversed creation-time order. Exact pair differences are in [the timestamp-gap CSV](phase_timestamp_gaps.csv); no calendar dates are published.
- **Stimulus duration:** local AVI container durations are approximately 88.93–89.88 seconds, whereas Publications I/II describe 100-second videos (PDF pp.91 and 117). This is a real metadata/documentation discrepancy; version or playback differences remain unresolved. Do not substitute the published duration for recorded media boundaries.
- **Stage and duration descriptions differ across publications:** the synopsis gives about 70/45 minutes for the two visits; Publication I gives about 90/60 minutes and separates the additional one-hour recall stage. These descriptions are not exact recording-duration specifications. Paper tests and off-screen activities may extend beyond gaze files. Cognitive scores, response accuracy and paper sketches have not been established as recovered outcomes here.

## 5. Figures

- [Experimental structure, SVG](figures/experimental_structure.svg): protocol-to-native-block correspondence and recorded-data structure.
- [All test variants and their orders, SVG](figures/test_orders.svg): all 26 labels, including complementary route assignments.
- [Participant-by-phase matrix, SVG](figures/participant_phase_coverage.svg), [PDF](figures/participant_phase_coverage.pdf), [PNG](figures/participant_phase_coverage.png).
- [Route-by-style coverage matrix, SVG](figures/participant_route_condition_coverage.svg), [PDF](figures/participant_route_condition_coverage.pdf), [PNG](figures/participant_route_condition_coverage.png).
- [Y01 complete-linkage example, SVG](figures/participant_Y01_linkage.svg): candidate code, three native identities, actual recordings/tests/media intervals, Parquet links.
- [O08/U02 unresolved-linkage example, SVG](figures/participant_O08_unresolved.svg): confirmed downstream links and a visibly separate, unapplied identity hypothesis.

Matrices use database-valid recordings only. Orange question marks mean an unresolved possible link, not recovered data assigned to O08. Unclassified identities have their own rows. The count of two indicates a repeated phase attempt, not two participants. DOT sources accompany the Graphviz SVGs.

## 6. Evidence, checks and reproducibility

`Recording → Participant/Test` and `MovieSeq → MediaSeq → Media → File` are exact database links. Unique known element GUIDs occur once each in `Test.ElementStructure`; their byte-occurrence order is a bounded probe, **not** a general NRBF tree decoder. Independently, all 162 complete learning blocks follow those movie orders in `MediaSeq.Start` chronology. The other valid records comprise 79 movie-free follow-ups, seven movie-free short/test attempts, and one partial test presentation. All 487 movie intervals reconcile exactly with recovered interval metadata. The 487 type-128 movie events have identical labels and start timestamps to MediaSeq. Type-256 labels match all movie ends, but 50/487 end timestamps differ, from -28,115 to +20 microseconds. MediaSeq boundaries remain the linkage source; event ends are not substituted. Generic event type names beyond these comparisons are not assumed.

Only bounded metadata, existing coverage/manifests, selected thesis pages and one frame per authored stimulus were read. No `.tgd`, sample Parquet or participant video was opened. Read-only SQLite access was used. SHA-256, size and modification-time checks confirm all eight metadata/document inputs unchanged; stimulus sizes and modification times also remain unchanged. [Machine-readable evidence and query ledger](metadata_evidence.json), [selected thesis evidence](thesis_evidence.json), and [visualization provenance](visualization_provenance.json) document the sources.

Reproduce with Python 3.10 from the workspace root:

```powershell
python scripts/exploration/reconstruct_experiment.py
python scripts/exploration/create_experiment_references.py
python scripts/exploration/visualize_experiment.py
```

The scripts use local Matplotlib 3.10.8 and graphviz Python 0.21 in `.deps/experimental_structure_py310`, existing PyArrow 22.0.0 in `.deps/tgd_core_py310`, and existing pypdf/OpenCV. Figures use standard Graphviz `dot` 3.0.0 from the installed Quarto WASM build, through a small local CLI adapter; native `dot` is used if installed. This is static document generation with no web application or custom layout algorithm. See [reproduction details](../../scripts/exploration/experimental_reconstruction_README.md).
