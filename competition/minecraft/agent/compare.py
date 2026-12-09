"""The compare command: pools eval run summaries into one base-versus-trained table.

    PYTHONPATH=competition/minecraft python3 -m agent.compare \\
        baseline=runs/base trained=runs/trained --baseline-label baseline --out runs/compare

Each positional `label=dir` names one run folder with the `summary.json` that agent.evaluate wrote. The command
writes `<out>/comparison.json` with per-run numbers and deltas and `<out>/comparison.md` with one table per metric.
A delta is the run value minus the baseline value, rounded to three decimals. Standard library only.
"""

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_METRICS = ("episodes", "solved", "success_rate", "mean_objective", "mean_turns", "mean_deaths")
_DELTA_METRICS = ("success_rate", "mean_objective")


def load_summary(path: Path) -> dict:
    """Read one run's summary. Exit naming the file when it is absent."""
    if not path.is_file():
        raise SystemExit(f"no eval summary at {path}, run agent.evaluate with --out {path.parent} first")
    return json.loads(path.read_text(encoding="utf-8"))


def build_comparison(runs: list[tuple[str, Path]], baseline_label: str) -> dict:
    """Pool the run summaries into the comparison record, with deltas against the baseline run."""

    def deltas(groups: dict) -> dict:
        base = groups[baseline_label]
        return {
            label: {metric: round(stats[metric] - base[metric], 3) for metric in _DELTA_METRICS}
            for label, stats in groups.items()
            if label != baseline_label
        }

    paths = {label: (directory / "summary.json").resolve() for label, directory in runs}
    summaries = {label: load_summary(path) for label, path in paths.items()}
    overall = {label: summary["overall"] for label, summary in summaries.items()}
    tasks = list(dict.fromkeys(task for summary in summaries.values() for task in summary["tasks"]))
    per_task = {
        task: {label: summary["tasks"][task] for label, summary in summaries.items() if task in summary["tasks"]}
        for task in tasks
    }
    return {
        "baseline": baseline_label,
        "runs": {label: str(path) for label, path in paths.items()},
        "overall": overall,
        "tasks": per_task,
        "deltas": {
            "overall": deltas(overall),
            # A task the baseline run lacks gets no deltas.
            **{task: deltas(groups) for task, groups in per_task.items() if baseline_label in groups},
        },
    }


def _format_stat(value: int | float) -> str:
    """Format one stat cell. Counts stay integers, floats carry three decimals."""
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def build_markdown(comparison: dict) -> str:
    """Render the comparison record as one table per metric, one row per task."""
    labels = list(comparison["runs"])
    baseline = comparison["baseline"]
    delta_columns = [f"Δ vs {baseline}" for label in labels if label != baseline]
    lines = [
        "# Eval comparison",
        "",
        f"Baseline `{baseline}`. Sources: {', '.join(comparison['runs'].values())}",
        "",
    ]
    for metric in _METRICS:
        show_deltas = metric in _DELTA_METRICS
        header = ["task", *labels, *delta_columns] if show_deltas else ["task", *labels]
        lines += [f"## {metric}", "", "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
        for task in ("overall", *comparison["tasks"]):
            groups = comparison["overall"] if task == "overall" else comparison["tasks"][task]
            row = [task]
            for label in labels:
                stats = groups.get(label)
                row.append(_format_stat(stats[metric]) if stats else "")
            if show_deltas:
                for label in labels:
                    if label == baseline:
                        continue
                    delta = comparison["deltas"].get(task, {}).get(label, {}).get(metric)
                    row.append(f"{delta:+.3f}" if delta is not None else "")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "runs", nargs="+", metavar="LABEL=DIR", help="labelled run folder holding summary.json, in table order"
    )
    parser.add_argument(
        "--baseline-label", default="", help="label the deltas are computed against, default the first label"
    )
    parser.add_argument("--out", type=Path, help="output folder, default `compare` beside the first run folder")
    args = parser.parse_args(argv)

    runs = []
    for spec in args.runs:
        label, sep, directory = spec.partition("=")
        if not sep or not label or not directory:
            parser.error(f"a run takes LABEL=DIR, got {spec!r}")
        runs.append((label, Path(directory)))
    labels = [label for label, _ in runs]
    if len(runs) < 2:
        parser.error(f"compare needs at least two runs, got {labels}")
    if len(set(labels)) != len(labels):
        parser.error(f"run labels repeat: {labels}")
    baseline = args.baseline_label or labels[0]
    if baseline not in labels:
        parser.error(f"--baseline-label is not one of the run labels {labels}: {baseline!r}")

    comparison = build_comparison(runs, baseline)
    out = args.out if args.out is not None else runs[0][1].parent / "compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2))
    (out / "comparison.md").write_text(build_markdown(comparison), encoding="utf-8")
    logger.info(
        "baseline %s, %d runs -> %s and %s", baseline, len(runs), out / "comparison.json", out / "comparison.md"
    )


if __name__ == "__main__":
    main()
