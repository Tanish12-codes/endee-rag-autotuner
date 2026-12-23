"""Runs the demo app without a browser, a token or a network."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[1]


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    # Empty values take priority over a developer's own .env file.
    monkeypatch.setenv("ENDEE_TOKEN", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()


def test_app_replays_saved_results_without_a_token(app: AppTest) -> None:
    assert not app.exception
    assert app.info[0].title == "Saved results"
    assert [s.value for s in app.subheader] == [
        "Before: Endee's hybrid defaults",
        "After: recommended by the tuner",
    ]
    assert len(app.expander) == 10
    assert app.toggle[0].disabled


def test_every_sample_question_can_be_shown(app: AppTest) -> None:
    options = app.selectbox(key="sample").options
    assert len(options) == 39
    ranks = [m.value for m in app.markdown if "Correct passage" in m.value]
    assert "rank 1" in ranks[1] and "rank 1" not in ranks[0]  # opens on an improvement
    for option in (options[7], options[-1]):
        app.selectbox(key="sample").select(option).run()
        assert not app.exception
        assert sum("Correct passage" in m.value for m in app.markdown) == 2
