"""Published numbers must come from the saved result files."""

import json
from pathlib import Path
from typing import Any

from endee_autotuner.final import render

ROOT = Path(__file__).parents[1]


def load(name: str) -> Any:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_report_matches_the_saved_results() -> None:
    report = render(load("dev_sweep.json"), load("test_results.json"), load("latency.json"))
    assert (ROOT / "results/README.md").read_text(encoding="utf-8") == report


def test_readme_numbers_match_the_saved_results() -> None:
    dev, test, latency = load("dev_sweep.json"), load("test_results.json"), load("latency.json")
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    names = {
        "dense": "**Dense, Endee defaults (recommended)**",
        "hybrid": "Hybrid, Endee defaults",
        "bm25": "BM25, Endee defaults",
    }
    for name, label in names.items():
        scores = test["scores"][name]
        row = f"| {label} | {scores['recall@5']:.3f} | {scores['ndcg@10']:.3f} |"
        assert f"{row} {latency[name]['p95_ms']} ms |" in readme

    assert test["recommended"] == "dense"
    gain = test["recommended_minus_other"]["hybrid"]["ndcg@10"]
    low, high = gain["ci95"]
    filters = dev["filter_settings"]["dense"]
    exact = test["exact_bm25_reference"]["bm25"]["ndcg@10"]
    for claim in (
        f"compared {dev['configurations']} configurations on {dev['questions']} questions",
        f"On {test['questions']} separate test questions",
        f"gains {gain['mean']:.3f} nDCG@10 (95% interval {low:.3f} to {high:.3f})",
        f"scores {exact:.3f}, against {test['scores']['bm25']['ndcg@10']:.3f} from Endee",
        f"from {filters['no filter']['ndcg@10']:.3f} "
        f"to {filters['filter, default threshold']['ndcg@10']:.3f}",
    ):
        assert claim in readme
