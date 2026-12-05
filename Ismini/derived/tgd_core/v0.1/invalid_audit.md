# Invalid-flag recording audit and timing warnings

All 15 database-invalid recordings were technically readable and recovered separately in `invalid_recovered/`. They contain 2,090 samples in total, between 13 and 265 per recording. None has a route-movie interval. Their scientific inclusion remains unresolved; recovery does not override the source flag.

4 files have slightly negative recording-relative timestamps at their beginning. All are retained without trimming or shifting. Details are in `completion_audit.json` and each recording manifest.

| Database validity | First native recording time (microseconds) | Negative samples in first row group | Last time inside DB duration |
|---|---:|---:|---|
| True | -931 | 1 | True |
| True | -820 | 1 | True |
| True | -157 | 1 | True |
| False | -3483 | 2 | True |

1 temporary-only asset group has no TGD or database recording row. It was not silently assigned to a participant or added to the 264-recording dataset. A reference-only quarantine ledger records it; the original files were not moved.

There are no missing, unsupported, or failed recordings among the 264 database-linked TGD targets.
