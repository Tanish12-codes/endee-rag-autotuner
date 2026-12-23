"""Downloads a varied sample of RBI circulars, slowly, with every page cached on disk."""

import logging
import random
import re
import time
from collections.abc import Callable
from pathlib import Path

import requests

from endee_autotuner.documents import PAGE_URL, Document, parse_circular

log = logging.getLogger(__name__)

USER_AGENT = "endee-rag-autotuner/0.1 (retrieval benchmark)"
MIN_CHARS = 800
MAX_CHARS = 60_000  # a few very long directions would otherwise dominate the corpus
MAX_SIMILARITY = 0.5


class CollectionStopped(Exception):
    """The site refused a request, so no further requests were made."""


class PageFetcher:
    def __init__(self, cache: Path, *, delay: float = 3.0) -> None:
        self._cache = cache
        self._delay = delay
        self._session = requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT

    def __call__(self, page_id: int) -> str:
        path = self._cache / f"{page_id}.html"
        if not path.exists():
            time.sleep(self._delay)
            response = self._session.get(PAGE_URL.format(id=page_id), timeout=30)
            if response.status_code != 200:
                raise CollectionStopped(f"HTTP {response.status_code} for {response.url}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        return decode_page(path.read_bytes())


def decode_page(content: bytes) -> str:
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("cp1252", errors="replace")


def collect(
    fetch: Callable[[int], str],
    *,
    first_id: int,
    last_id: int,
    target: int,
    max_requests: int,
    seed: int = 7,
) -> list[Document]:
    """Visit page ids in a seeded random order, keeping circulars that add something new.

    RBI often issues the same text once per type of bank. Keeping those copies would make
    several passages equally correct for one question, so near-duplicates are skipped.
    """
    ids = list(range(first_id, last_id + 1))
    random.Random(seed).shuffle(ids)
    kept: list[tuple[Document, set[str]]] = []
    for page_id in ids[:max_requests]:
        if len(kept) >= target:
            break
        document = parse_circular(page_id, fetch(page_id))
        reason = _reject(document, [shingles for _, shingles in kept])
        if document and not reason:
            kept.append((document, _shingles(document.text)))
        log.info("%s %s (%d kept)", page_id, reason or "kept", len(kept))
    return sorted((d for d, _ in kept), key=lambda d: d.id)


def _reject(document: Document | None, kept: list[set[str]]) -> str | None:
    if document is None:
        return "no circular"
    if not MIN_CHARS <= len(document.text) <= MAX_CHARS:
        return f"length {len(document.text)}"
    shingles = _shingles(document.text)
    if any(len(shingles & other) / len(shingles | other) > MAX_SIMILARITY for other in kept):
        return "near-duplicate"
    return None


def _shingles(text: str, size: int = 5) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + size]) for i in range(max(1, len(words) - size + 1))}
