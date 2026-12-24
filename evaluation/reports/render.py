"""Report rendering. Every number comes from the report; nothing is filled in."""

from dataclasses import asdict
from typing import Any

from evaluation.benchmarks import BenchmarkReport


def to_dict(report: BenchmarkReport) -> dict[str, Any]:
    """Return the report as JSON-ready data."""
    return {
        "dataset": report.dataset,
        "created_at": report.created_at.isoformat(),
        "k_values": report.k_values,
        "indexing_ms": report.indexing_ms,
        "experiments": [
            {
                "name": result.experiment.name,
                "config": asdict(result.experiment.config),
                "question_count": result.question_count,
                "metrics": result.metrics,
                "latency": asdict(result.latency),
                "questions": [asdict(question) for question in result.questions],
            }
            for result in report.results
        ],
    }


def to_markdown(report: BenchmarkReport) -> str:
    """Return the report as a Markdown document."""
    count = report.results[0].question_count
    lines = [
        f"# Benchmark: {report.dataset}",
        "",
        f"Measured {report.created_at:%Y-%m-%d %H:%M} UTC on {count} questions.",
    ]
    if report.indexing_ms is not None:
        lines.append(f"Indexing took {report.indexing_ms / 1000:.1f} s.")
    names = list(dict.fromkeys(name for result in report.results for name in result.metrics))
    ranking = [name for name in names if name == "mrr" or "@" in name]
    ranking.sort(key=lambda name: (name == "mrr", name.partition("@")[0] != "recall"))
    answers = [name for name in names if name not in ranking]
    lines += ["", "## Retrieval", "", *_table(report, ranking, latency=True)]
    if answers:
        lines += ["", "## Answers", "", *_table(report, answers, latency=False)]
    return "\n".join(lines) + "\n"


def _table(report: BenchmarkReport, names: list[str], *, latency: bool) -> list[str]:
    header = ["Experiment", *(_title(name) for name in names)]
    if latency:
        header += ["Mean latency", "p95 latency"]
    rows = [f"| {' | '.join(header)} |", f"|{'---|' * len(header)}"]
    for result in report.results:
        cells = [result.experiment.name]
        cells += [f"{result.metrics[n]:.3f}" if n in result.metrics else "n/a" for n in names]
        if latency:
            cells += [f"{result.latency.mean_ms:.0f} ms", f"{result.latency.p95_ms:.0f} ms"]
        rows.append(f"| {' | '.join(cells)} |")
    return rows


def _title(name: str) -> str:
    metric, _, k = name.partition("@")
    label = {"mrr": "MRR", "ndcg": "NDCG"}.get(metric, metric.replace("_", " ").capitalize())
    return f"{label}@{k}" if k else label
