"""Splits circulars into passages along their numbered clauses."""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from endee_autotuner.documents import Document

MIN_CHARS = 250
MAX_CHARS = 1500  # stays under the embedding model's 512-token limit for normal prose

# "3. Text", "4.2 Text" or "12) Text", but not a table row such as "1 | Text".
_CLAUSE = re.compile(r"(\d{1,3}(?:\.\d{1,3})*)[.)]?\s+(?!\|)\S")


@dataclass(frozen=True)
class Chunk:
    """``text`` always equals ``document.text[start:end]``."""

    id: str
    document: Document
    start: int
    end: int
    clause: str | None

    @property
    def text(self) -> str:
        return self.document.text[self.start : self.end]


@dataclass
class _Span:
    start: int
    end: int
    clause: str | None


def chunk_document(
    document: Document, *, min_chars: int = MIN_CHARS, max_chars: int = MAX_CHARS
) -> list[Chunk]:
    spans = _merge_small(
        list(_pack(_pieces(document.text, max_chars), max_chars)), min_chars, max_chars
    )
    return [
        Chunk(f"{document.id}-{s.start:06d}", document, s.start, s.end, s.clause) for s in spans
    ]


def _pieces(text: str, max_chars: int) -> Iterator[tuple[_Span, bool]]:
    """Lines, cut further where one is too long. The flag marks the start of a clause."""
    start = 0
    clause: str | None = None
    for line in text.split("\n"):
        match = _CLAUSE.match(line)
        if match:
            clause = match.group(1)
        offset = 0
        while offset < len(line):
            end = _cut(line, offset, max_chars)
            yield _Span(start + offset, start + end, clause), bool(match) and offset == 0
            offset = end
            while offset < len(line) and line[offset] == " ":
                offset += 1
        start += len(line) + 1


def _cut(line: str, offset: int, max_chars: int) -> int:
    """Where to end a piece: at the line end, else a sentence end, else a space."""
    limit = offset + max_chars
    if len(line) <= limit:
        return len(line)
    for separator in (". ", "; ", " "):
        position = line.rfind(separator, offset + max_chars // 2, limit)
        if position != -1:
            return position + len(separator.rstrip())
    return limit


def _pack(pieces: Iterator[tuple[_Span, bool]], max_chars: int) -> Iterator[_Span]:
    """Join the pieces of one clause for as long as they fit."""
    current: _Span | None = None
    for piece, starts_clause in pieces:
        if current and not starts_clause and piece.end - current.start <= max_chars:
            current.end = piece.end
            continue
        if current:
            yield current
        current = piece
    if current:
        yield current


def _merge_small(spans: list[_Span], min_chars: int, max_chars: int) -> list[_Span]:
    """Join fragments too short to mean much alone onto the passage before them."""
    merged: list[_Span] = []
    for span in spans:
        previous = merged[-1] if merged else None
        if (
            previous
            and min(span.end - span.start, previous.end - previous.start) < min_chars
            and span.end - previous.start <= max_chars
        ):
            previous.end = span.end
            previous.clause = previous.clause or span.clause
        else:
            merged.append(span)
    return merged
