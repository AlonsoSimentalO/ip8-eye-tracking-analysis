# RQ1 preparation review and published-benchmark qualification

Date: 2026-11-14. Companion to the frozen phases 1-2 release; no new analytical
dataset, rescoring, feature extraction, participant exclusion or model fitting.

## Structural review

The preparation output seal verifies. All 81 people have both supplied scores;
486 unique expected person/stimulus combinations include 483 captured and three
explicitly missing O08 episodes. Missing quality is null, not zero. The complete
487-interval census retains the other four unclassified intervals. All output
hashes and consumed review-input hashes were checked.

## Published benchmarks: an unresolved discrepancy that must remain visible

| Scope / source | MRT median; low / ties / high | VSM median; low / ties / high |
|---|---|---|
| Supplied young scores, N=42 | 22; 20 / 3 / 19 | 20; 19 / 5 / 18 |
| Publication I, thesis PDF 94 | 20; 19 / 5 / 18 | 22; 20 / 3 / 19 |
| Supplied all-81 scores | 16; 36 / 9 / 36 | 14; 38 / 4 / 39 |
| Publication III, thesis PDF 130 | Median not specified here; 36 / 9 / 36 | Median not specified here; 38 / 4 / 39 |

The young-only median and split counts match the opposite measure's labels in
Publication I. That suggests a possible label transposition in the publication,
but **does not establish it**. Historical scoring/version differences are another
possibility. Do not swap the imported columns or alter scores to match the paper.
The supplied field bounds and all-81 split counts are internally consistent with
the named instruments and Publication III; they do not prove raw scoring rules.

Published benchmark disagreement is not a source-import or cross-view conflict:
all supplied views agree on the imported values. It is a separate scientific
qualification. Request confirmation of the young-only publication labels/version
before claiming exact replication or interpreting the final ability coefficients.
Supplied scores remain usable as explicitly labeled historical evidence for a
bounded preparation/measurement pilot; full independent validation is not claimed.

## Gate A and next boundary

Phases 1-2 have completed their import and descriptive support work. There is
observable age/ability score overlap, but its density and model precision are not
established by marginal range intersection. Learning-quality differences by age
and style are substantial (notably the Realistic sample-pooled 38.14% younger
versus 70.87% older). These are measurement diagnostics, not cognitive effects.

Proceed only to a bounded feature-validation pilot after review. No final
feature eligibility or analysis cohort is frozen. Resolve/document the young
score-label benchmark issue and test measurement sensitivity before final
age/ability inference. A feature pilot can be selected by source coverage/quality
without using favorable outcome associations.

The evidence file stores only targeted PDF pages 38, 94 and 130. The benchmark
CSV contains aggregate counts, not new low/high group assignments for analysis.
No median split was added to the participant table. All historical releases and
the original paper remain unchanged.

Reproduce: `.venv/Scripts/python.exe -B tools/check_rq1_preparation.py` with a new
`--output` directory. Use `--run` to identify the exact frozen preparation release.
