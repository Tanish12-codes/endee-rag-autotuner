"""Before and after tuning, side by side: uv run streamlit run streamlit_app.py"""

from functools import cache
from pathlib import Path

import streamlit as st

from endee_autotuner.answers import PASSAGES_USED, Answer, AnswerError, GroqModel, answer
from endee_autotuner.config import ConfigError, load_groq_settings, load_settings
from endee_autotuner.demo import DemoData, LiveSearcher, SavedSearcher, Searcher, SideResult
from endee_autotuner.embedding import DenseEncoder
from endee_autotuner.final import describe
from endee_autotuner.questions import Question
from endee_autotuner.runs import QueryVectors
from endee_autotuner.sparse import Bm25Encoder
from endee_autotuner.store import EndeeStore

ANY = "Any"
CUSTOM = "Your own question"
SAMPLE = "Test question"


@st.cache_resource(show_spinner="Loading the circulars")
def load_data() -> DemoData:
    return DemoData(Path(__file__).parent)


@st.cache_resource(show_spinner="Connecting to Endee")
def live_searcher() -> LiveSearcher:
    dense, sparse = DenseEncoder(), Bm25Encoder()
    encode = cache(lambda text: QueryVectors(dense.query(text), sparse.query(text)))
    return LiveSearcher(load_data(), EndeeStore(load_settings()), encode)


@st.cache_data(show_spinner="Writing an answer", max_entries=200)
def write_answer(question: str, passages: tuple[str, ...]) -> Answer:
    settings = load_groq_settings()
    if settings is None:
        raise AnswerError("GROQ_API_KEY is not set")
    return answer(question, passages, GroqModel(settings.api_key, settings.models))


def show_side(name: str, result: SideResult, question: Question, write: bool) -> None:
    ranks = [n for n, c in enumerate(result.passages, 1) if data.answers(question, c)]
    if question.evidence:
        found = f"Correct passage at rank {ranks[0]}" if ranks else "Correct passage not in top 10"
        st.markdown(f":material/{'check_circle' if ranks else 'cancel'}: **{found}**")
    st.caption(f"Search took {result.ms:.0f} ms")

    shown = result.passages[:PASSAGES_USED]
    if write:
        show_answer(question, [c.text for c in shown])
    if not shown:
        st.info("No passage matches these filters.")
    for rank, chunk in enumerate(shown, 1):
        document = chunk.document
        clause = f", clause {chunk.clause}" if chunk.clause else ""
        with st.container(border=True):
            st.markdown(f"**[{rank}]** [{escape(document.title)}]({document.url}){clause}")
            if data.answers(question, chunk):
                st.badge("Answers the question", icon=":material/check:", color="green")
            st.caption(f"{document.circular_number} · {document.date}")
            with st.expander("Read the passage", key=f"passage-{name}-{rank}"):
                st.text(chunk.text)


def show_answer(question: Question, passages: list[str]) -> None:
    try:
        result = write_answer(question.text, tuple(passages))
    except AnswerError as error:
        st.error(str(error), title="No answer was written")
        return
    if result.status == "not_found":
        st.warning("The passages found do not answer this question.", title="Not found")
    elif result.status == "uncited":
        st.warning(escape(result.text), title="This answer has no valid citation, so check it")
    else:
        st.info(escape(result.text), title="Answer")


def escape(text: str) -> str:
    """Show text as written, without reading it as Markdown."""
    return "".join(f"\\{c}" if c in "\\`*_{}[]()#$~:<>|" else c for c in text)


st.set_page_config(page_title="Endee RAG autotuner", layout="wide")
st.title("Endee RAG autotuner")
st.markdown(
    "The same question over 80 Reserve Bank of India circulars, searched with Endee's default "
    "hybrid settings and with the configuration the tuner recommends."
)

data = load_data()
better, same, worse = data.tally()
st.markdown(
    f"Over {better + same + worse} test questions, the recommendation ranked the right passages "
    f"better on **{better}**, the same on **{same}** and worse on **{worse}**."
)
searcher: Searcher
try:
    searcher = live_searcher()
    live = True
except ConfigError:
    searcher = SavedSearcher(data)
    live = False
    st.info(
        "ENDEE_TOKEN is not set, so this shows saved search results for the test questions. "
        "Add a token to ask your own.",
        title="Saved results",
    )

mode = SAMPLE
if live:
    mode = st.segmented_control(
        "Question source", [SAMPLE, CUSTOM], default=SAMPLE, required=True, key="mode"
    )
if mode == CUSTOM:
    text_col, department_col, year_col = st.columns([3, 1, 1])
    text = text_col.text_input("Question", key="question", max_chars=300)
    departments = sorted({d.department for d in data.documents})
    years = sorted({d.date[:4] for d in data.documents}, reverse=True)
    department = department_col.selectbox("Department", [ANY, *departments])
    year = year_col.selectbox("Year", [ANY, *years])
    question = Question(
        "custom",
        "",
        "",
        text.strip(),
        None if department == ANY else department,
        None if year == ANY else int(year),
    )
else:
    question = st.selectbox(
        "Question",
        data.samples,
        index=data.opening_sample(),
        format_func=lambda q: f"{q.text} ({q.type})",
        key="sample",
    )
    if question.filter:
        st.caption(f"Filters: {question.department}, {question.year}")

if not question.text:
    st.stop()

can_write = load_groq_settings() is not None
write = st.toggle(
    "Write a cited answer from the top 5 passages",
    disabled=not can_write,
    help=None if can_write else "Add GROQ_API_KEY to .env to turn this on.",
)
results = {
    "before": searcher.search(data.before, question),
    "after": searcher.search(data.after, question),
}

score = results["after"].top_score
if score is not None and score < data.weak_match_below:
    st.warning(
        "The best passage is only loosely similar to the question, so the circulars may not "
        "answer it. This check is rough and sometimes flags good questions.",
        title="Weak match",
    )

sides = {
    "before": ("Before: Endee's hybrid defaults", data.before),
    "after": ("After: recommended by the tuner", data.after),
}
for column, (name, (heading, config)) in zip(
    st.columns(2, gap="large"), sides.items(), strict=True
):
    with column:
        st.subheader(heading)
        st.caption(describe({k: v for k, v in vars(config).items() if v is not None}))
        show_side(name, results[name], question, write)

st.divider()
scores = data.test_results["scores"]
st.caption(
    f"On all {data.test_results['questions']} test questions, nDCG@10 is "
    f"{scores['hybrid']['ndcg@10']:.3f} before and "
    f"{scores[data.test_results['recommended']]['ndcg@10']:.3f} after. "
    "This is not an official RBI service. Check the linked circular before relying on an answer."
)
