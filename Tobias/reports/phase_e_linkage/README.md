# Tobias E.1: protocol, participant and source-linkage walkthroughs

Date: 2026-11-06. Added after Phase F to complete the applicable Ismini-style reconstruction artifacts requested by the user. This supplements the earlier reports and leaves all original data and frozen recovery/structure/quality artifacts unchanged.

## Global evidence chain

![Protocol-to-data overview](figures/01_protocol_to_data.png)

[Zoomable SVG](figures/01_protocol_to_data.svg) / [PDF](figures/01_protocol_to_data.pdf) / [editable DOT](figures/01_protocol_to_data.dot).

The overview connects the thesis-supported design to actual native entities, TGD/eventmonitor files, recovered Parquet, external exports and activity annotations. Solid arrows identify exact keys or verified source correspondences; dashed arrows identify protocol/candidate interpretation. The thesis establishes design meanings, not person identity or missing response scores.

[Detailed database relationships](figures/02_database_lineage.png): [SVG](figures/02_database_lineage.svg), [PDF](figures/02_database_lineage.pdf). The CRC layer is shown explicitly because raw page Media.Name is not the export's media label.

## Participant zooms and exceptions

| Walkthrough | What can be followed | Diagram |
|---|---|---|
| [VS01 complete case](cases/VS01.md) | Candidate code -> native participant -> recording/test/sequence -> actual visualizations/questionnaires -> native files -> Parquet -> TSV evidence | [PNG](figures/03_VS01_complete.png), [SVG](figures/03_VS01_complete.svg), [PDF](figures/03_VS01_complete.pdf) |
| [VS13 repeated attempts](cases/VS13.md) | Same native identity, preserved partial and complete attempts; exact source/output/count links | [PNG](figures/04_VS13_attempts.png), [SVG](figures/04_VS13_attempts.svg), [PDF](figures/04_VS13_attempts.pdf) |
| [VS17 registration ambiguity](cases/VS17.md) | Empty registration versus recorded native ID; candidate-code relationship remains distinct from exact recording linkage | [PNG](figures/06_VS17_registration.png), [SVG](figures/06_VS17_registration.svg), [PDF](figures/06_VS17_registration.pdf) |
| [VS29 incomplete captured task coverage](cases/VS29.md) | Four captured visualizations with no mapped AnC questionnaires or End instruction | [PNG](figures/05_VS29_incomplete.png), [SVG](figures/05_VS29_incomplete.svg), [PDF](figures/05_VS29_incomplete.pdf) |
| [PS active versus legacy designs](cases/PS_legacy.md) | Three distinct source identities; active four-condition versus legacy three-condition configuration, actual intervals and reference proof | [PNG](figures/07_PS_legacy.png), [SVG](figures/07_PS_legacy.svg), [PDF](figures/07_PS_legacy.pdf) |

## How the recorded experiment unfolded

[VS actual timelines](figures/08_observed_timelines_VS.png): [SVG](figures/08_observed_timelines_VS.svg), [PDF](figures/08_observed_timelines_VS.pdf).

[PS actual timelines](figures/09_observed_timelines_PS.png): [SVG](figures/09_observed_timelines_PS.svg), [PDF](figures/09_observed_timelines_PS.pdf).

These are actual unchanged intervals in native recording-relative minutes, not a schematic presentation order. Each panel uses its own elapsed-time scale. Visualization, questionnaires, unclassified pages and no-web intervals remain distinct. Q1B is hatched. Gaps are not filled. Page envelopes in the case tables are labelled separately from summed observed durations, so first-to-last time is not mistaken for continuous exposure. Loading/initial sky, off-screen activities, camera viewpoint and route passes are not reconstructed from these labels.

## Exact links and validation scope

- [All 48 recording/source/output/reference links](recording_source_linkage.csv): native participant/recording/test/sequence UUIDs, physical paths, samples, footer/hash/header checks and reference route.
- [Seven-recording activity walkthroughs](case_activity_walkthroughs.csv): TestElementIds, actual times, duration sums, sample counts, visit/WebPage/MediaSeq/CRC IDs.
- [Selected page-to-CRC lineage](case_page_crc_linkage.csv): exact native key chain behind export media context.
- [Machine-readable evidence](evidence.json), [protocol](protocol.json), [source guards](verification.json), [documentation/figure verification](documentation_verification.json).

All 48 recovered recording links, totaling 4,711,223 samples, were checked against DB metadata, native headers, current file hashes, Parquet footers and prior external-reference results. No core gaze rows were newly decoded or processed. Hashing reads source bytes but does not reconvert data.

VS core external validation is direct Parquet-versus-TSV. PS core validation used native-versus-TSV; Phase D's complete binary roundtrip binds those native fields to preserved Parquet, giving a transitive link. Both sources additionally have direct Parquet-clock/TSV-context checks from Phase E. These are ten core measurements at historical export precision, not all export columns, exact pixel projection or calibration accuracy.

## Methodological continuity

[Ismini-parity review](parity_review.md) records exactly which applicable artifacts are now present and what remains limited. The shared [dataset/test reconstruction baseline](../../../Research&Management/dataset_reconstruction_standard.md) and [root AGENTS.md](../../../AGENTS.md) persist the user's preference for future work. Future datasets should receive equivalent applicable reconstruction, with source/design differences and pending components stated explicitly.

The earlier E/F scientific results and participant assignments were not changed. No attempt was excluded, no identity hypothesis applied, no PS analytical role decided and no inference/model training performed. The source diagram render was refined before delivery to keep PS identities separate; initial render protocol/source are archived in `render_history/`.

Reproduce from `Tobias/`:

```powershell
python -B scripts/structure/build_linkage_walkthroughs.py
python -B scripts/structure/export_linkage_previews.py
python -B scripts/structure/document_linkage_walkthroughs.py
python -B scripts/structure/verify_linkage_walkthroughs.py
```

Standard Graphviz dot uses the existing local Quarto engine. Local headless Edge renders generated SVGs to PNG/PDF; no remote pages are opened. The two temporal figures use existing Matplotlib. DOT sources and SVGs remain the editable/vector diagram originals. No packages were installed.
