from endee_autotuner.chunking import chunk_document
from endee_autotuner.documents import Document


def document(text: str) -> Document:
    return Document("rbi-1", "Title", "RBI/2026-27/1", "2026-04-01", "Payments", "url", text)


def test_each_clause_becomes_its_own_chunk() -> None:
    text = "\n".join(["Intro " + "a" * 300, "2. " + "b" * 300, "(i) sub", "3.1 " + "c" * 300])
    chunks = chunk_document(document(text))
    assert [c.clause for c in chunks] == [None, "2", "3.1"]
    assert chunks[1].text.endswith("(i) sub")


def test_offsets_point_at_the_source_and_nothing_is_lost() -> None:
    text = "\n".join(["Short.", "2. " + "Some words here. " * 300, "| row", "x" * 4000, "End"])
    source = document(text)
    chunks = chunk_document(source, max_chars=1000)
    assert all(c.text == text[c.start : c.end] and len(c.text) <= 1000 for c in chunks)
    assert "".join("".join(c.text for c in chunks).split()) == "".join(text.split())
    assert len({c.id for c in chunks}) == len(chunks)


def test_table_rows_and_short_fragments_do_not_start_chunks() -> None:
    text = "\n".join(["2. " + "a" * 300, "1 | Bank | 5%", "Yours faithfully"])
    assert len(chunk_document(document(text))) == 1
