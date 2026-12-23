"""Before and after tuning, side by side: uv run streamlit run streamlit_app.py"""

from functools import cache
from pathlib import Path
from string import punctuation

import streamlit as st

from endee_autotuner.answers import PASSAGES_USED, Answer, AnswerError, GroqModel, answer
from endee_autotuner.config import ConfigError, load_groq_settings, load_settings
from endee_autotuner.demo import (
    DemoData,
    LiveSearcher,
    SavedSearcher,
    Searcher,
    movement,
)
from endee_autotuner.embedding import DenseEncoder
from endee_autotuner.final import describe
from endee_autotuner.questions import Question
from endee_autotuner.runs import QueryVectors
from endee_autotuner.sparse import Bm25Encoder
from endee_autotuner.store import EndeeStore

ANY = "Any"
CUSTOM = "Ask your own"
SAMPLE = "Test questions"
REPO = "https://github.com/Tanish12-codes/endee-rag-autotuner"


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


def show_side(question: Question, side: str, *, write: bool) -> None:
    result, other = results[side], results["after" if side == "before" else "before"]
    other_ranks = {c.id: n for n, c in enumerate(other.passages, 1)}
    if question.evidence:
        show_verdict([n for n, c in enumerate(result.passages, 1) if data.answers(question, c)])
    shown = result.passages[:PASSAGES_USED]
    if not shown:
        st.info("No passage matches these filters. Try a wider department or year.")
        return
    if write:
        show_answer(question, [c.text for c in shown])
    for rank, chunk in enumerate(shown, 1):
        document = chunk.document
        clause = f", clause {chunk.clause}" if chunk.clause else ""
        with st.container(gap="xsmall", key=f"{side}-{rank}"):
            st.markdown(f"**{rank}** &nbsp; **{escape(document.title)}**{clause}")
            number = escape(document.circular_number)
            st.markdown(f":small[[{number}]({document.url}) · {document.date}]")
            with st.container(horizontal=True, gap="xsmall"):
                if data.answers(question, chunk):
                    st.badge("Answers the question", icon=":material/check:", color="green")
                moved = movement(rank, other_ranks.get(chunk.id), is_after=side == "after")
                st.badge(moved, color="gray")
            with st.expander(
                "Read the passage", type="compact", key=f"{side}-{question.id}-{chunk.id}"
            ):
                before, answer_text, after = data.highlight(question, chunk)
                marked = f":green-background[{escape(answer_text)}]" if answer_text else ""
                st.markdown(f"{escape(before)}{marked}{escape(after)}")


def show_verdict(ranks: list[int]) -> None:
    if ranks:
        st.markdown(f"#### :green[:material/check_circle:] Right passage at rank {ranks[0]}")
    else:
        st.markdown("#### :material/cancel: Right passage not in the top 10")


def show_answer(question: Question, passages: list[str]) -> None:
    with st.container(border=True, gap="xsmall"):
        st.caption("Written answer, with the passages it used")
        try:
            result = write_answer(question.text, tuple(passages))
        except AnswerError as error:
            st.error(str(error), title="No answer was written")
            return
        if result.status == "not_found":
            st.markdown("**Not found.** The top 5 passages do not answer this question.")
        elif result.status == "uncited":
            st.warning(escape(result.text), title="This answer has no valid citation, so check it")
        else:
            st.markdown(escape(result.text))


def escape(text: str) -> str:
    """Show text as written, without reading it as Markdown."""
    escaped = "".join(f"\\{c}" if c in punctuation else c for c in text)
    return escaped.replace("\n", "  \n")


def pick_sample() -> Question:
    groups = {"All": data.samples, **data.by_outcome()}
    group_col, question_col = st.columns([2, 3], vertical_alignment="bottom")
    group = group_col.segmented_control(
        "Show questions the tuned search ranked",
        list(groups),
        default="All",
        required=True,
        format_func=lambda name: f"{name} ({len(groups[name])})",
        size="large",
        key="outcome",
    )
    options = groups[group]
    # Open on the first question that shows a typical improvement.
    index = options.index(groups["Better"][0]) if group == "All" else 0
    question: Question = question_col.selectbox(
        "Test question", options, index=index, format_func=lambda q: q.text, key="sample"
    )
    if question.filter:
        st.caption(f"Searched only in {question.department}, {question.year}")
    return question


def ask_question() -> Question:
    departments = sorted({d.department for d in data.documents})
    years = sorted({d.date[:4] for d in data.documents}, reverse=True)
    with st.form("ask", border=False):
        text = st.text_input(
            "Your question",
            placeholder="Can a bank charge a penalty for closing a loan early?",
            max_chars=300,
            key="question",
        )
        with st.container(horizontal=True, vertical_alignment="bottom"):
            department = st.selectbox("Department", [ANY, *departments], width=320)
            year = st.selectbox("Year", [ANY, *years], width=140)
            st.form_submit_button("Search", type="primary", icon=":material/search:")
    return Question(
        "custom",
        "",
        "",
        text.strip(),
        None if department == ANY else department,
        None if year == ANY else int(year),
    )


def show_scores() -> None:
    scores = data.test_results["scores"]
    tuned, default = scores[data.test_results["recommended"]], scores["hybrid"]
    better, same, worse = map(len, data.by_outcome().values())
    quality, recall, tally = st.columns(3)
    quality.metric(
        "Ranking quality (nDCG@10)",
        f"{tuned['ndcg@10']:.3f}",
        f"{tuned['ndcg@10'] - default['ndcg@10']:+.3f}",
        delta_description="over hybrid defaults",
        help="1 is best. It rewards putting the right passages near the top.",
        border=True,
        height="stretch",
    )
    recall.metric(
        "Right passages in the top 5",
        f"{tuned['recall@5']:.0%}",
        f"{100 * (tuned['recall@5'] - default['recall@5']):+.0f} points",
        delta_description="over hybrid defaults",
        help="Recall@5, averaged over the test questions.",
        border=True,
        height="stretch",
    )
    tally.metric(
        "Questions ranked better",
        f"{better} of {len(data.samples)}",
        f"{same} the same, {worse} worse",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )


st.set_page_config(
    page_title="Endee RAG autotuner", page_icon=":material/compare_arrows:", layout="wide"
)
data = load_data()
searcher: Searcher
try:
    searcher = live_searcher()
    live = True
except ConfigError:
    searcher = SavedSearcher(data)
    live = False

st.title("Endee RAG autotuner")
st.markdown(
    f"See how tuning changes what Endee finds in {len(data.documents)} Reserve Bank of India "
    "circulars."
)
show_scores()

if not live:
    st.info(
        "This shows saved search results, because ENDEE_TOKEN is not set. Add a token to ask "
        "your own questions.",
        title="Saved results",
    )
can_write = load_groq_settings() is not None
with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    mode = SAMPLE
    if live:
        mode = st.segmented_control(
            "Question source",
            [SAMPLE, CUSTOM],
            default=SAMPLE,
            required=True,
            label_visibility="collapsed",
            key="mode",
        )
    write = st.toggle(
        "Write an answer from the top 5 passages",
        value=can_write,
        disabled=not can_write,
        help=None if can_write else "Add GROQ_API_KEY to .env to turn this on.",
    )
question = ask_question() if mode == CUSTOM else pick_sample()
if not question.text:
    st.caption("Type a question to compare both searches.")
    st.stop()

results = {
    "before": searcher.search(data.before, question),
    "after": searcher.search(data.after, question),
}

score = results["after"].top_score
if mode == CUSTOM and score is not None and score < data.weak_match_below:
    st.warning(
        "The best passage is only loosely similar to your question, so the circulars may not "
        "answer it. This check is rough and sometimes flags good questions.",
        title="Weak match",
    )

sides = {
    "before": ("Before", data.before, "Endee defaults"),
    "after": ("After", data.after, "recommended by the tuner"),
}
for column, (side, (label, config, source)) in zip(
    st.columns(2, gap="medium"), sides.items(), strict=True
):
    settings = describe({k: v for k, v in vars(config).items() if v is not None})
    caption = f"{config.method.capitalize()} search, {source} · {results[side].ms:.0f} ms"
    with column, st.card(label, caption=caption, help=settings):
        show_side(question, side, write=write)

st.caption(
    f"Scores cover {len(data.samples)} test questions that were not used for tuning. "
    f"[Full results]({REPO}/blob/main/results/README.md). This is not an official RBI service, so "
    "check the linked circular before relying on an answer."
)
