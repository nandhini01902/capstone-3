# Human annotation guide

## Page-boundary ground truth
For each document, assign a `visit_ids` value to every page. Pages belonging to the same visit share an ID; IDs increase when a new visit begins. Example: pages `[A,A,B,B,B,C]` have `visit_ids: [0,0,1,1,1,2]`.

The JSONL schema is one document per line:

```json
{"doc_id":"doc-001","pages":["OCR text page 1","OCR text page 2"],"visit_ids":[0,1]}
```

Annotate from the source record, not from the model prediction. Use a second reviewer or adjudication for ambiguous boundaries. Split train/validation/calibration/test by document, never by page, to avoid leakage.

## Predicted-visit review
The pipeline creates `results/review_sheet.csv`. Reviewers fill `human_valid`:
- `1`: the proposed page range is exactly one complete visit.
- `0`: it merges visits, splits a visit, or otherwise has an incorrect range.

`start` and `end` are zero-based inclusive page indices. Preserve `doc_id`, `start`, and `end` exactly. Review a simple random sample of unflagged visits as well as flagged visits; a flagged-enriched sample alone cannot produce unbiased false-flag rates.

## Weekly monitoring CSV
Create one row per human-reviewed document with `week,doc_id,tp,fp,fn,stratum,weight`.
- `tp`, `fp`, `fn`: exact-boundary counts versus the adjudicated ground truth.
- `stratum`: sampling group; use `all` for simple random sampling.
- `weight`: population count in the stratum divided by number reviewed in that stratum for that week. For simple random sampling, use `N/n`.

Never put real PHI in this repository. Use de-identified/approved data and do not send PHI to an external LLM without institutional approval.
