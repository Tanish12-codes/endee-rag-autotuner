"""The labelled evaluation questions.

A label is a document plus an exact quote from it, not a chunk id, so labels stay valid when
the chunking changes.
"""

import csv
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from endee_autotuner.chunking import Chunk
from endee_autotuner.documents import Document

TYPES = ("lookup", "paraphrase", "filtered", "unanswerable")
SPLITS = ("dev", "test")
REVIEWED = ("ok", "drop")


class QuestionError(Exception):
    """The question file has rows that need fixing."""


@dataclass(frozen=True)
class Evidence:
    document_id: str
    start: int
    end: int


@dataclass
class Question:
    id: str
    split: str
    type: str
    text: str
    department: str | None = None
    year: int | None = None
    evidence: list[Evidence] = field(default_factory=list)

    @property
    def filter(self) -> list[dict[str, Any]] | None:
        conditions: list[dict[str, Any]] = []
        if self.department:
            conditions.append({"department": {"$eq": self.department}})
        if self.year:
            conditions.append({"year": {"$eq": self.year}})
        return conditions or None


def load_questions(
    path: Path, documents: Sequence[Document], *, require_review: bool = True
) -> list[Question]:
    """Read the review file, checking every row. Rows marked ``drop`` are left out.

    A question may span several rows, one for each passage that answers it.
    """
    by_id = {d.id: d for d in documents}
    questions: dict[str, Question] = {}
    problems: list[str] = []
    for line, row in enumerate(_read_rows(path), start=2):
        if row["review"].lower() == "drop":
            continue
        try:
            if require_review and row["review"].lower() not in REVIEWED:
                raise ValueError("not reviewed yet")
            _add_row(row, questions, by_id)
        except ValueError as error:
            problems.append(f"row {line} ({row['id']}): {error}")
    if problems:
        shown = "\n  ".join(problems[:10])
        raise QuestionError(f"{len(problems)} rows need attention:\n  {shown}")
    return list(questions.values())


def review_progress(path: Path) -> tuple[int, int]:
    """How many rows have been reviewed, and how many there are."""
    rows = _read_rows(path)
    return sum(row["review"].lower() in REVIEWED for row in rows), len(rows)


def is_relevant(chunk: Chunk, evidence: Evidence) -> bool:
    """Whether a chunk holds most of the evidence, or is mostly made up of it."""
    if chunk.document.id != evidence.document_id:
        return False
    overlap = min(chunk.end, evidence.end) - max(chunk.start, evidence.start)
    return overlap >= 0.5 * min(chunk.end - chunk.start, evidence.end - evidence.start)


def _read_rows(path: Path) -> list[dict[str, str]]:
    # utf-8-sig: Excel needs the marker to show characters such as the rupee sign correctly.
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [
            {key: (value or "").strip() for key, value in row.items() if key}
            for row in csv.DictReader(file)
        ]


def _add_row(
    row: dict[str, str], questions: dict[str, Question], documents: dict[str, Document]
) -> None:
    if row["type"] not in TYPES or row["split"] not in SPLITS:
        raise ValueError(f"unknown type or split: {row['type']!r}, {row['split']!r}")
    question = Question(
        row["id"],
        row["split"],
        row["type"],
        row["question"],
        row["department"] or None,
        int(row["year"]) if row["year"] else None,
    )
    if not question.text:
        raise ValueError("the question is empty")
    if question.type == "unanswerable":
        if row["document_id"] or row["evidence"]:
            raise ValueError("an unanswerable question cannot have evidence")
    else:
        question.evidence.append(_locate(row, documents))
    existing = questions.setdefault(question.id, question)
    if existing is not question:
        if (existing.text, existing.split) != (question.text, question.split):
            raise ValueError("rows with the same id must have the same question and split")
        existing.evidence.extend(question.evidence)


def _locate(row: dict[str, str], documents: dict[str, Document]) -> Evidence:
    document = documents.get(row["document_id"])
    if document is None:
        raise ValueError(f"unknown document {row['document_id']!r}")
    quote = row["evidence"].replace("\r\n", "\n")
    if not quote:
        raise ValueError("the evidence is empty")
    if (count := document.text.count(quote)) != 1:
        raise ValueError(f"the evidence appears {count} times in {document.id}, expected once")
    start = document.text.index(quote)
    return Evidence(document.id, start, start + len(quote))
