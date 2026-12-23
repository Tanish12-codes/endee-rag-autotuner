"""Circulars as plain text, parsed from the RBI website's HTML."""

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup, Tag

PAGE_URL = "https://www.rbi.org.in/Scripts/BS_CircularIndexDisplay.aspx?Id={id}"

DEPARTMENTS = {
    "DOR": "Regulation",
    "DBR": "Regulation",
    "FIDD": "Financial Inclusion",
    "DPSS": "Payments",
    "FMRD": "Financial Markets Regulation",
    "FMOD": "Financial Markets Operations",
    "FED": "Foreign Exchange",
    "A.P.": "Foreign Exchange",
    "DOS": "Supervision",
    "DCM": "Currency",
    "MPD": "Monetary Policy",
    "IDMD": "Government Debt",
    "DGBA": "Government Banking",
    "CEPD": "Consumer Protection",
    "FINTECH": "FinTech",
}


@dataclass(frozen=True)
class Document:
    """``text`` is one block per line. Labels and chunks point into it by character offset."""

    id: str
    title: str
    circular_number: str
    date: str  # ISO 8601
    department: str
    url: str
    text: str


def parse_circular(page_id: int, html: str) -> Document | None:
    """Parse one circular page, or return None if the page holds no dated circular."""
    outer = BeautifulSoup(html, "html.parser").find("table", class_="tablebg")
    if not isinstance(outer, Tag):
        return None
    body = outer.find("table", class_="td")
    headers = [_text(h) for h in outer.find_all("td", class_="tableheader")]
    if not isinstance(body, Tag) or not headers:
        return None

    blocks = _blocks(body)
    date = next((d for b in blocks[:8] if (d := _parse_date(b))), None)
    number = next((b for b in blocks[:4] if re.search(r"\d{4}-\d{2,4}", b)), None)
    if date is None or number is None:
        return None
    return Document(
        id=f"rbi-{page_id}",
        title=headers[-1],
        circular_number=number,
        date=date,
        department=_department(number),
        url=PAGE_URL.format(id=page_id),
        text="\n".join(blocks),
    )


def save_documents(path: Path, documents: Iterable[Document]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(d), ensure_ascii=False) + "\n" for d in documents]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def load_documents(path: Path) -> list[Document]:
    with path.open(encoding="utf-8") as file:
        return [Document(**json.loads(line)) for line in file]


def _blocks(node: Tag) -> list[str]:
    """Text blocks in reading order. Rows of data tables become one ``a | b`` line each."""
    blocks: list[str] = []
    inline: list[str] = []

    def flush() -> None:
        if text := _clean(" ".join(inline)):
            blocks.append(text)
        inline.clear()

    for child in node.children:
        if not isinstance(child, Tag):
            inline.append(str(child))
        elif child.name == "tr" and len(cells := child.find_all(["td", "th"], recursive=False)) > 1:
            flush()
            if row := " | ".join(t for c in cells if (t := _text(c))):
                blocks.append(row)
        elif child.name in ("p", "li", "h1", "h2", "h3", "h4") and not child.find(["table", "p"]):
            flush()
            if text := _text(child):
                blocks.append(text)
        elif child.find(["p", "table", "tr", "td", "li"]) or child.name in ("tr", "td", "div"):
            flush()
            blocks.extend(_blocks(child))
        else:
            inline.append(_text(child))
    flush()
    return blocks


def _text(node: Tag) -> str:
    return _clean(node.get_text(" "))


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,.;:)])", r"\1", text)


def _parse_date(text: str) -> str | None:
    match = re.search(r"\b([A-Z][a-z]+) (\d{1,2}), ?(\d{4})\b", text)
    if not match:
        return None
    try:
        return datetime.strptime(" ".join(match.groups()), "%B %d %Y").date().isoformat()
    except ValueError:
        return None


def _department(number: str) -> str:
    upper = number.upper().replace(" ", "")  # some are written "A. P. (DIR Series)"
    found = [(upper.find(code), name) for code, name in DEPARTMENTS.items() if code in upper]
    return min(found)[1] if found else "Other"
