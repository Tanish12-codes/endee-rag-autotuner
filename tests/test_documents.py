from pathlib import Path

import pytest
import requests

from endee_autotuner.collect import CollectionStopped, PageFetcher, collect
from endee_autotuner.documents import load_documents, parse_circular, save_documents

PAGE = """<table class="tablebg"><tr><td class="tableheader">12 kb</td></tr>
<tr><td class="tableheader"><b>{title}</b></td></tr><tr><td><table class="td"><tr><td>
<p>RBI/2025-26/10<br>CO.DPSS.No.S1/02/2025-26</p><p align="right">May 09, 2025</p>
<p>{body}</p><table><tr><td>Limit</td><td>&#8377;5,000</td></tr></table>
<p>Yours <b>faithfully</b>,</p></td></tr></table></td></tr></table>"""


def page(title: str = "Wallet limits", body: str = "1. Text") -> str:
    return PAGE.format(title=title, body=body)


def test_parse_reads_metadata_and_table_rows() -> None:
    document = parse_circular(42, page())
    assert document is not None
    assert (document.id, document.title, document.date) == ("rbi-42", "Wallet limits", "2025-05-09")
    assert document.department == "Payments"
    assert document.circular_number == "RBI/2025-26/10 CO.DPSS.No.S1/02/2025-26"
    assert document.text.split("\n")[2:] == ["1. Text", "Limit | ₹5,000", "Yours faithfully,"]


def test_department_is_found_despite_spacing() -> None:
    html = page().replace("CO.DPSS.No.S1/02/2025-26", "A. P. (DIR Series) Circular No. 08")
    document = parse_circular(1, html)
    assert document is not None
    assert document.department == "Foreign Exchange"


def test_parse_ignores_pages_without_a_circular() -> None:
    assert parse_circular(1, "<html><table class='tablebg'></table></html>") is None


def test_documents_survive_a_round_trip(tmp_path: Path) -> None:
    document = parse_circular(42, page())
    assert document is not None
    save_documents(tmp_path / "corpus.jsonl", [document])
    assert load_documents(tmp_path / "corpus.jsonl") == [document]


def test_collect_skips_near_duplicates_and_stops_at_the_target() -> None:
    def fetch(page_id: int) -> str:
        topic = "same" if page_id % 2 else f"topic{page_id}"
        return page(body=" ".join(f"{topic}{i}" for i in range(200)))

    documents = collect(fetch, first_id=1, last_id=20, target=5, max_requests=20)
    assert len(documents) == 5
    assert sum(int(d.id.removeprefix("rbi-")) % 2 for d in documents) <= 1


def test_fetcher_stops_when_refused_and_caches_successes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    response = requests.Response()
    response.status_code, response.url = 418, "https://example.test"
    monkeypatch.setattr(requests.Session, "get", lambda *a, **k: response)
    fetch = PageFetcher(tmp_path, delay=0)
    with pytest.raises(CollectionStopped, match="418"):
        fetch(1)
    (tmp_path / "2.html").write_bytes("caf\u00e9 \u2019".encode("cp1252"))
    assert fetch(2) == "caf\u00e9 \u2019"
