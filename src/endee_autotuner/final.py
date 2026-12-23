"""The final comparison on the held-out test questions, and the written report."""

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from endee_autotuner.metrics import METRICS, latency_summary, mean_scores
from endee_autotuner.questions import Question
from endee_autotuner.runs import Budget, Encode, RunStore, SearchSettings, search
from endee_autotuner.store import HybridCollection
from endee_autotuner.tuner import (
    DEFAULTS,
    Config,
    Labels,
    Scores,
    SparseRanker,
    by_type,
    dense_run,
    difference,
    evaluate,
)

LATENCY_ROUNDS = 2
_LABELS = {
    "dense": "Dense, defaults",
    "bm25": "BM25, defaults",
    "hybrid": "Hybrid, defaults",
    "recommended": "Tuned",
    "top_score": "Top score in tuning",
}


@dataclass(frozen=True)
class Choice:
    """What the tuning questions decided, fixed before the test questions are used."""

    recommended: Config
    top_score: Config
    reference: Config

    @property
    def compared(self) -> dict[str, Config]:
        """The defaults and the chosen configurations, without repeats."""
        configs = dict(DEFAULTS)
        for name in ("recommended", "top_score"):
            if (config := getattr(self, name)) not in configs.values():
                configs[name] = config
        return configs

    @property
    def recommended_name(self) -> str:
        return next(n for n, c in self.compared.items() if c == self.recommended)


def final_plan(
    choice: Choice, questions: Sequence[Question]
) -> list[tuple[SearchSettings, Sequence[Question]]]:
    settings = {c.settings: None for c in choice.compared.values()}
    reference = choice.reference
    if reference.ef_search:
        settings[dense_run(reference.limit, reference.ef_search)] = None
    return [(s, questions) for s in settings]


def final_results(
    choice: Choice,
    questions: Sequence[Question],
    labels: Labels,
    runs: RunStore,
    exact: SparseRanker,
) -> dict[str, Any]:
    """Scores from the same single requests an application would send."""
    configs, reference = choice.compared, choice.reference
    chosen = choice.recommended_name
    scores: dict[str, Scores] = {}
    for name, config in configs.items():
        rankings = [runs.ranking(config.settings, q) for q in questions]
        scores[name] = [
            labels.score(q, config.rank(r.dense, r.sparse))
            for q, r in zip(questions, rankings, strict=True)
        ]
    hybrid = evaluate(reference, questions, labels, runs, exact)
    return {
        "questions": len(questions),
        "recommended": chosen,
        "configs": {name: _settings(c) for name, c in configs.items()},
        "scores": {name: mean_scores(s) for name, s in scores.items()},
        "recommended_minus_other": {
            n: difference(scores[chosen], scores[n]) for n in scores if n != chosen
        },
        "by_question_type": {name: by_type(questions, s) for name, s in scores.items()},
        "exact_bm25_reference": {
            "bm25": mean_scores(evaluate(DEFAULTS["bm25"], questions, labels, runs, exact)),
            "hybrid": mean_scores(hybrid),
            "hybrid_config": _settings(reference),
            "hybrid_minus_recommended": difference(hybrid, scores[chosen]),
        },
        "per_question_ndcg@10": {
            q.id: {name: round(s[i]["ndcg@10"], 4) for name, s in scores.items()}
            for i, q in enumerate(questions)
        },
    }


def latency_cost(choice: Choice, questions: Sequence[Question]) -> int:
    return LATENCY_ROUNDS * len(questions) * sum(c.settings.cost for c in choice.compared.values())


def measure_latency(
    choice: Choice,
    questions: Sequence[Question],
    collection: HybridCollection,
    encode: Encode,
    budget: Budget,
) -> dict[str, Any]:
    """Time each configuration, one request at a time and in turn, so none gets a quieter spell."""
    budget.require(latency_cost(choice, questions))
    timings: dict[str, list[float]] = {name: [] for name in choice.compared}
    vectors = {q.id: encode(q.text) for q in questions}
    for _ in range(LATENCY_ROUNDS):
        for question in questions:
            for name, config in choice.compared.items():
                budget.spend(config.settings.cost)
                started = time.perf_counter()
                results = search(collection, vectors[question.id], question, config.settings)
                config.rank([h.id for h in results.dense], [h.id for h in results.sparse])
                timings[name].append((time.perf_counter() - started) * 1000)
    return {name: latency_summary(t) for name, t in timings.items()}


def render(dev: Mapping[str, Any], test: Mapping[str, Any], latency: Mapping[str, Any]) -> str:
    """The report as Markdown. Every number comes from the saved result files."""
    reference = test["exact_bm25_reference"]
    chosen = test["recommended"]
    overlap = dev["exact_bm25_reference"]["endee_top10_overlap"]
    labels = {
        name: (_LABELS[name] + (" (recommended)" if name == chosen else ""))
        for name in test["scores"]
    }
    return f"""# Results

Generated by `endee-autotune evaluate` from the JSON files in this folder.

**Recommended:** {describe(test["configs"][chosen])}

The recommendation was fixed on the {dev["questions"]} tuning questions before the
{test["questions"]} test questions were used.

## Test questions

{_header([*METRICS, "fields searched", "p50 ms", "p95 ms"])}
{
        _lines(
            _line(
                label,
                [
                    *_scores(test["scores"][name]),
                    str(1 + (test["configs"][name]["method"] == "hybrid")),
                    f"{latency[name]['p50_ms']:.1f}",
                    f"{latency[name]['p95_ms']:.1f}",
                ],
            )
            for name, label in labels.items()
        )
    }

Latency is measured from the client, one search at a time, including the network and fusion but not
the query embedding. Each figure covers {latency[chosen]["requests"]} requests.

### Is the difference real?

Mean gain per question of the recommended configuration over each alternative, with a 95% bootstrap
interval. If the interval includes 0, the data does not show a difference.

{_header(METRICS, first="Compared with")}
{
        _lines(
            _line(labels[name], [_delta(change[m]) for m in METRICS])
            for name, change in test["recommended_minus_other"].items()
        )
    }

### nDCG@10 by question type

{_header(list(test["by_question_type"][chosen]))}
{
        _lines(
            _line(label, [f"{t['ndcg@10']:.3f}" for t in test["by_question_type"][name].values()])
            for name, label in labels.items()
        )
    }

### What complete BM25 results would give

Endee's sparse search leaves out some matching documents
([details](../docs/endee-feedback.md#a-sparse-search-leaves-out-matching-documents)). On the tuning
questions, it returned {
        overlap:.0%} of the exact BM25 top 10. These rows use BM25 computed locally over
the same passages. Endee does not return these results today, so they are a reference and never a
recommendation.

{_header(METRICS)}
{_line("Exact BM25", _scores(reference["bm25"]))}
{_line("Dense + exact BM25", _scores(reference["hybrid"]))}
{
        _line(
            "Dense + exact BM25, gain over recommended",
            [_delta(reference["hybrid_minus_recommended"][m]) for m in METRICS],
        )
    }

## Tuning questions

{dev["configurations"]} configurations on {dev["questions"]} questions. The best of each method by
{dev["selection_metric"]} is shown. These scores are optimistic, because the configurations were
chosen on the same questions.

{_header(["configuration", *METRICS])}
{
        _lines(
            _line(method, [describe(row["config"]), *_scores(row["scores"])])
            for method, row in dev["best_per_method"].items()
        )
    }

The top score's gain over the recommended configuration in {dev["selection_metric"]} is
{_delta(dev["top_score_minus_recommended"][dev["selection_metric"]])}. A hybrid search does
more work and has more settings, so it is recommended only when that interval stays above 0.

### Filter settings

nDCG@10 on the filtered tuning questions. The corpus has fewer passages than Endee's lowest
threshold (1,000), so the threshold is not expected to matter here.

{_header(list(dev["filter_settings"]))}
{
        _lines(
            _line(
                variant,
                [f"{dev['filter_settings'][f][variant]['ndcg@10']:.3f}" for f in ("dense", "bm25")],
            )
            for variant in dev["filter_settings"]["dense"]
        )
    }
"""


def describe(config: Mapping[str, Any]) -> str:
    settings = ", ".join(f"`{k}={v}`" for k, v in config.items() if k != "method")
    return f"{config['method']} ({settings})"


def _header(columns: Sequence[str], first: str = "") -> str:
    return f"| {first} | {' | '.join(columns)} |\n|---|{'---|' * len(columns)}"


def _line(label: str, cells: Sequence[str]) -> str:
    return f"| {label} | {' | '.join(cells)} |"


def _delta(change: Mapping[str, Any]) -> str:
    low, high = change["ci95"]
    return f"{change['mean']:+.3f} ({low:+.3f} to {high:+.3f})"


def _settings(config: Config) -> dict[str, Any]:
    return {k: v for k, v in vars(config).items() if v is not None}


def _scores(scores: Mapping[str, float]) -> list[str]:
    return [f"{scores[m]:.3f}" for m in METRICS]


def _lines(lines: Iterable[str]) -> str:
    return "\n".join(lines)
