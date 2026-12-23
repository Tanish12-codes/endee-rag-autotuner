"""Runs the demo app without a browser, a token or a network."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from endee_autotuner.demo import movement

ROOT = Path(__file__).parents[1]


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    # Empty values take priority over a developer's own .env file.
    monkeypatch.setenv("ENDEE_TOKEN", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()


def verdicts(app: AppTest) -> list[str]:
    return [m.value for m in app.markdown if "Right passage" in m.value]


def test_app_replays_saved_results_without_a_token(app: AppTest) -> None:
    assert not app.exception
    assert app.info[0].title == "Saved results"
    assert [card.label for card in app.card] == ["Before", "After"]
    assert len(app.expander) == 10
    assert app.toggle[0].disabled


def test_app_hides_technical_numbers(app: AppTest) -> None:
    shown = [e.label + str(e.help) for e in app.metric]
    shown += [c.label + str(c.caption_text) + str(c.help_text) for c in app.card]
    shown += [e.value for e in (*app.markdown, *app.caption)]
    for term in ("nDCG", "Recall@", "ef_search", "rrf_k", " ms"):
        assert not any(term in text for text in shown)


def test_app_opens_on_an_improvement(app: AppTest) -> None:
    before, after = verdicts(app)
    assert "rank 1" in after and "rank 1" not in before
    assert any("Up from" in m.value for m in app.markdown)


@pytest.mark.parametrize(("outcome", "count"), [("Better", 26), ("Same", 9), ("Worse", 4)])
def test_questions_can_be_listed_by_outcome(app: AppTest, outcome: str, count: int) -> None:
    app.segmented_control(key="outcome").set_value(outcome).run()
    assert not app.exception
    options = app.selectbox(key="sample").options
    assert len(options) == count
    app.selectbox(key="sample").select(options[-1]).run()
    assert not app.exception
    assert len(verdicts(app)) == 2


def test_movement_reads_correctly_from_both_sides() -> None:
    assert movement(1, 3, is_after=True) == "Up from 3"
    assert movement(3, 1, is_after=False) == "Moves to 1"
    assert movement(4, 2, is_after=True) == "Down from 2"
    assert movement(2, 2, is_after=True) == "Same rank"
    assert movement(5, None, is_after=True) == "New in the top 10"
    assert movement(5, None, is_after=False) == "Dropped from the top 10"
