import pytest
from endee import EndeeException
from fake_server import fake_endee

from endee_autotuner import cli
from endee_autotuner.config import Settings
from endee_autotuner.smoke import run_smoke
from endee_autotuner.sparse import SparseMode
from endee_autotuner.store import EndeeStore


@pytest.mark.parametrize(
    ("bm25_status", "mode"),
    [
        (200, SparseMode.SERVER_IDF),
        (400, SparseMode.CLIENT_IDF),
        (402, SparseMode.CLIENT_IDF),
        (403, SparseMode.CLIENT_IDF),
    ],
)
def test_smoke_passes_in_either_sparse_mode(bm25_status: int, mode: SparseMode) -> None:
    with fake_endee(bm25_status) as server:
        report = run_smoke(EndeeStore(Settings("t", server.base_url)))
        assert report.passed, report.checks
        assert report.sparse_mode is mode
        assert (report.bm25_rejection is None) == (mode is SparseMode.SERVER_IDF)
        assert server.collections == {}


def test_collection_is_deleted_when_a_step_fails() -> None:
    with fake_endee() as server:
        server.search_status = 402
        with pytest.raises(EndeeException):
            run_smoke(EndeeStore(Settings("t", server.base_url)))
        assert server.collections == {}


def test_bad_token_is_not_mistaken_for_missing_bm25() -> None:
    with fake_endee(bm25_status=401) as server, pytest.raises(EndeeException):
        run_smoke(EndeeStore(Settings("t", server.base_url)))


def test_cli_reports_a_missing_token(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ENDEE_TOKEN", "")
    assert cli.main(["smoke"]) == 1
    assert "ENDEE_TOKEN is not set" in capsys.readouterr().err


def test_token_is_hidden_from_repr() -> None:
    assert "secret" not in repr(Settings("secret"))
