# E. Participants, experimental execution and cross-source linkage

The reconstructed study has 60 EVE source codes and 62 session rows. Exactly 60 sessions contain actual scene/sensor data; the two additional rows are empty registrations for codes with another populated session. All 60 execute 64 recognition, eight sequence, 32 JRD and three difficulty responses. There are 3,120 paired scene intervals and 6,420 behavioural response records, accounting for all 6,240 scene-event and 10,260 sensor rows.

## Participant reconstruction

59 source codes match native Participant.Tag exactly and have one linked recording each. Condition A has 30 gaze participants, condition B has 29; behaviour has 30/30. RE-S043(source B1309) has two native registrations and a complete behavioural session but no current recording. This is consistent with the thesis's one missing gaze participant due to failed calibration; the individual cause is not independently established.

The 99 native IDs represent 83 registrations matching main-study codes plus 16 unclassified registrations. Forty IDs have no recording. Eighteen study codes have multiple native registrations, including RE-S031 with five, of which only one is recorded. These are not 99 study people. [Full registration ledger](../../derived/experimental_structure/v1/native_participant_registrations.csv).

Exact source-code joins are marked separately from inferred biological identity. No spelling correction or date-based person merge is applied. [All 60 people](../../derived/experimental_structure/v1/participants.csv), [all 62 EVE sessions](../../derived/experimental_structure/v1/eve_sessions.csv), [59 complete recording/native/Parquet links](../../derived/experimental_structure/v1/recording_coverage.csv).

## Executed routes and timing

Scene names such as VideoR1, RecallTaskB1 and JRD_B1 identify **presentation block 1**. The B in task-scene labels does not assign source condition B. Actual routes 1-4 are recovered independently from building identifiers in recognition, sequence and JRD logs within each block. All 240 route placements across 60 people agree with configured route order. For videos, this associates the preceding video with its block tasks; it is not independent verification of video frames. [Route evidence](../../derived/experimental_structure/v1/executed_route_linkage.csv).

Native clock 0 is recording-relative microseconds. Recording.Start is a device/uptime clock, not an epoch date. Tracker timestamps are a separate clock and are not directly interpreted as host UTC. The external export gives a constant host-local origin within 1 ms. SQLite CreationDate independently corroborates that origin within 1.011 ms for all 59. Native Space events provide 8-15 matching prompt ends per recording; native key timestamps precede EVE scene-end logs by 3.7-91.9 ms. Some task transitions have no matching logged Space event and remain unassigned as keyboard anchors.

The 4,602 half-open sample-index segments partition every recovered row exactly once. Leaf scene envelopes and unassigned capture gaps are explicit; training and other pre-capture activities are not stretched into missing gaze. Clock correspondence does not establish video-frame onset accuracy. [Clock models](clock_models.csv), [independent native-origin test](native_clock_origin_check.csv), [Space evidence](clock_key_corroboration.csv), [synchronization summary](synchronization.csv).

[All observed scenes](../../derived/experimental_structure/v1/scene_intervals.parquet), [sample partitions](../../derived/experimental_structure/v1/activity_intervals.parquet), [behaviour-to-gaze response markers](../../derived/experimental_structure/v1/behaviour_gaze_linkage.parquet). Response markers identify the first native sample at/after a response-log time, not a fixation window or trial stimulus onset.

## Behavioural and questionnaire recovery

Recognition solutions and JRD angles are joined by exact displayed building names to `final_tests_with_V5.sql`. The scene order, scene definitions, question definitions and task-descriptor text sets are compatible with the final snapshot. Importantly, 123 descriptor rows have different IDs between snapshots, so their numeric IDs are **not** used for cross-snapshot scoring. All 3,840 recognition and 1,920 JRD trials resolve a unique key; the JRD angle/position table is internally consistent. Seven recognition timeouts remain explicit. Sequence 480 responses are all valid four-building permutations, but the correct-order key is absent. [Raw/scored behavioural sidecar](../../derived/experimental_structure/v1/behavioural_trials.parquet).

All 60 ages, sex responses, 15 SBSOD items and six gaming categories are available. Age mean 25.25, SD 3.1116, sex 24/36 and SBSOD median 4.7333 match thesis summaries. Questionnaire matrices use zero-based flattened positions. Their dimensions and one selection per row are checked. Because the source scale is 1=agree through 7=disagree, positively worded SBSOD items are recoded 8-response to express high ability consistently; negative-item responses already have that orientation.

Five of the selected questionnaire groups have multiple stored versions:two changed SBSOD responses and three identical repeats. All versions are retained; the largest auto-increment answer ID supplies the last-persisted descriptive view. This assumes insertion order, not an independently observed response timestamp. [Questionnaire versions](../../derived/experimental_structure/v1/questionnaire_versions.csv), [SBSOD item scores](../../derived/experimental_structure/v1/sbsod_items.csv).

The final Survey archive has 61 response versions for all 60 study codes. One code has an empty and a populated attempt; both are retained. Thirteen people answered all 24 test items; 47 have fewer. Since this is a timed test, blanks are not automatically treated as export corruption or grounds for exclusion. VSM scoring remains unresolved without the authoritative answer key. No IP, email, name or free-text identifying fields are copied. [Pseudonymous responses](../../derived/experimental_structure/v1/vsm_responses.csv).

## Materials and limits

All 54 ASF containers were probed using bounded header analysis and contain audio streams only. Fifty-two referenced audio files are present; 59 screen and 59 user-camera references are unavailable. The precise database media chain is MediaSeq.MediaId -> Media.MediaId -> Media.FileId -> File.FileId. [Media ledger](../../derived/experimental_structure/v1/media_linkage.csv), [audio probes](audio_stream_audit.json), [SQLite schema](sqlite_schema.json).

Thesis Figure 4.2 labels panel A standard height and panel B increased height. That figure caption alone does not prove the same assignment for EVE source codes. Source A/B and actual executed building variants agree, but height-code meaning remains provisional. Authored route videos, explicit building AOIs and authoritative sequence/VSM keys were not found in the available materials.

## Detailed visual evidence

- [01 global protocol sources](figures/01_global_protocol_sources.png) ([SVG](figures/01_global_protocol_sources.svg), [PDF](figures/01_global_protocol_sources.pdf), [DOT source](figures/01_global_protocol_sources.dot)).
- [02 database relationships](figures/02_database_relationships.png) ([SVG](figures/02_database_relationships.svg), [PDF](figures/02_database_relationships.pdf), [DOT source](figures/02_database_relationships.dot)).
- [03 complete A](figures/03_complete_A.png) ([SVG](figures/03_complete_A.svg), [PDF](figures/03_complete_A.pdf), [DOT source](figures/03_complete_A.dot)).
- [04 complete B](figures/04_complete_B.png) ([SVG](figures/04_complete_B.svg), [PDF](figures/04_complete_B.pdf), [DOT source](figures/04_complete_B.dot)).
- [05 missing gaze and orphans](figures/05_missing_gaze_and_orphans.png) ([SVG](figures/05_missing_gaze_and_orphans.svg), [PDF](figures/05_missing_gaze_and_orphans.pdf), [DOT source](figures/05_missing_gaze_and_orphans.dot)).
- [06 repeated records](figures/06_repeated_records.png) ([SVG](figures/06_repeated_records.svg), [PDF](figures/06_repeated_records.pdf), [DOT source](figures/06_repeated_records.dot)).
- [07 low availability case](figures/07_low_availability_case.png) ([SVG](figures/07_low_availability_case.svg), [PDF](figures/07_low_availability_case.pdf), [DOT source](figures/07_low_availability_case.dot)).
- [08 external reference coverage](figures/08_external_reference_coverage.png) ([SVG](figures/08_external_reference_coverage.svg), [PDF](figures/08_external_reference_coverage.pdf), [DOT source](figures/08_external_reference_coverage.dot)).
- [09 clock bridge](figures/09_clock_bridge.png) ([SVG](figures/09_clock_bridge.svg), [PDF](figures/09_clock_bridge.pdf), [DOT source](figures/09_clock_bridge.dot)).
- [14 experimental design](figures/14_experimental_design.png) ([SVG](figures/14_experimental_design.svg), [PDF](figures/14_experimental_design.pdf), [DOT source](figures/14_experimental_design.dot)).
- [15 native registrations](figures/15_native_registrations.png) ([SVG](figures/15_native_registrations.svg), [PDF](figures/15_native_registrations.pdf), [DOT source](figures/15_native_registrations.dot)).
- [10 timeline A](figures/10_timeline_A.png) ([SVG](figures/10_timeline_A.svg), [PDF](figures/10_timeline_A.pdf)).
- [10 timeline B](figures/10_timeline_B.png) ([SVG](figures/10_timeline_B.svg), [PDF](figures/10_timeline_B.pdf)).
- [10 timeline low availability](figures/10_timeline_low_availability.png) ([SVG](figures/10_timeline_low_availability.svg), [PDF](figures/10_timeline_low_availability.pdf)).
- [11 all recording chronology](figures/11_all_recording_chronology.png) ([SVG](figures/11_all_recording_chronology.svg), [PDF](figures/11_all_recording_chronology.pdf)).
- [12 participant route coverage](figures/12_participant_route_coverage.png) ([SVG](figures/12_participant_route_coverage.svg), [PDF](figures/12_participant_route_coverage.pdf)).
- [13 thesis visual context](figures/13_thesis_visual_context.png) ([SVG](figures/13_thesis_visual_context.svg), [PDF](figures/13_thesis_visual_context.pdf)).

[Participant narratives and exact scene keys](participant_walkthroughs.md), [exception audit](exception_audit.json), [metadata audit](metadata_audit_summary.json), [reconstruction script](../../scripts/reconstruct.py), [supplementary audit script](../../scripts/metadata_audit.py), [manifest](../../derived/experimental_structure/v1/manifest.json).
