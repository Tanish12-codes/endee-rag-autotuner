# Corpus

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
