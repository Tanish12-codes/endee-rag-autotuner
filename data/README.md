# Data

## Corpus

`corpus.jsonl` holds the text of 80 circulars, one per line, with the title, circular number, date,
department and source URL.

**Source:** Reserve Bank of India, https://www.rbi.org.in, collected on 23 December 2026. RBI's
copyright policy permits accurate reproduction with acknowledgement. RBI does not endorse this
project. The text may since have been amended or withdrawn, so use the source URL for any real
decision.

**Selection:** `endee-autotune collect` visits circular pages in a seeded random order, waits three
seconds between requests, and stops if the site refuses one. It skips:

- texts under 800 or over 60,000 characters
- near-duplicates, because RBI often issues the same text once per type of bank, which would leave
  one question with several equally correct sources

**Format:** `text` has one paragraph or table row per line, with table cells separated by ` | `.
The web pages have no page numbers, so passages are cited by clause number.

## Questions

`questions.csv` holds 110 questions with labelled answers. The labels were drafted
first, then reviewed by hand on 23 December 2026. The loader refuses unreviewed rows.

| Type | Questions | What it tests |
| --- | --- | --- |
| `lookup` | 38 | an exact number, date or clause |
| `paraphrase` | 40 | everyday wording that differs from the circular |
| `filtered` | 20 | the answer depends on the department and year filters |
| `unanswerable` | 12 | the corpus has no answer |

Each row links a question to one passage that answers it. A question with several correct passages
has several rows with the same `id`. Labels are exact quotes from a document, not chunk ids, so they
stay valid when the chunking changes.

**To change or add a question**, edit the row and fill in the `review` column:

- `ok`: the question is sensible and the quote answers it. Fix the row first if it needs it.
- `drop`: leave the row out.

`evidence` must stay an exact copy of the circular's text. If you use Excel, save as "CSV UTF-8". Then
run `uv run endee-autotune questions`, which checks every label against the corpus.

**Splits:** 66 `dev` questions are for tuning and 44 `test` questions are only for the final report.
Questions about the same circular, or with the same wording, are always in the same split.
