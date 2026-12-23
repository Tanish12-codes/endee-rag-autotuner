import pytest

from endee_autotuner.answerability import choose_threshold, rates
from endee_autotuner.answers import INSTRUCTIONS, answer


class FakeModel:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        assert system == INSTRUCTIONS
        self.prompts.append(user)
        return self.reply


def test_answer_keeps_the_citations_the_reader_can_check() -> None:
    model = FakeModel("The limit is 5,000 [2]. It applies to banks【1】.")
    result = answer("What is the limit?", ["first", "second"], model)
    assert (result.status, result.cited) == ("answered", (1, 2))
    assert "[2] second" in model.prompts[0]


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ("NOT_FOUND", "not_found"),
        ("", "not_found"),
        ("The limit is 5,000.", "uncited"),
        ("The limit is 5,000 [1][7].", "uncited"),  # there is no passage 7
    ],
)
def test_answers_that_cannot_be_checked_are_not_shown_as_answers(reply: str, status: str) -> None:
    assert answer("q", ["only"], FakeModel(reply)).status == status


def test_nothing_retrieved_means_not_found_without_asking_the_model() -> None:
    model = FakeModel("made up [1]")
    assert answer("q", [], model).status == "not_found"
    assert model.prompts == []


def test_threshold_separates_the_two_groups_when_it_can() -> None:
    threshold = choose_threshold([0.8, 0.9], [0.3, 0.6])
    assert threshold == 0.7
    assert rates([0.8, 0.9], [0.3, 0.6], threshold) == {
        "answerable_kept": "2/2",
        "unanswerable_refused": "2/2",
    }
