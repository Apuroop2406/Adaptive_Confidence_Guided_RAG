"""Research plots for ACG-RAG experiment outputs."""

from pathlib import Path
from typing import Dict, Optional

from .evaluation import ExperimentMetrics, load_experiment_results


def create_research_plots(
    metrics: Dict[str, ExperimentMetrics],
    output_dir: Path,
    result_paths: Optional[Dict[str, Path]] = None,
) -> None:
    """Generate individual research plots and a compact comparison dashboard."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot generation.")
        return
    if not metrics:
        print("No metrics to plot.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    labels = {"baseline": "Baseline RAG", "adaptive": "Adaptive RAG", "adaptive_confidence": "ACG-RAG"}
    modes = list(metrics)
    colors = ["#35618f", "#d47d35", "#3d8b69"]

    def save_bar(filename: str, title: str, ylabel: str, values: list[float]) -> None:
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.bar([labels.get(mode, mode) for mode in modes], values, color=colors[:len(modes)])
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.3)
        fig.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def metric_values(field: str) -> list[float]:
        return [float(getattr(metrics[mode], field) or 0.0) for mode in modes]

    # Keep the main comparison in one figure so the result is easy to present.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("RAG Experiment Dashboard", fontsize=17, fontweight="bold")
    axis = axes[0, 0]
    quality_fields = ["arda", "cci"]
    quality_labels = ["ARDA", "CCI"]
    positions = list(range(len(modes)))
    width = 0.34
    for offset, field, label in [(-width / 2, quality_fields[0], quality_labels[0]), (width / 2, quality_fields[1], quality_labels[1])]:
        axis.bar([position + offset for position in positions], metric_values(field), width=width, label=label)
    axis.set_title("Retrieval Quality")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1)
    axis.set_xticks(positions, [labels.get(mode, mode) for mode in modes], rotation=12)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)

    axis = axes[0, 1]
    quality_fields = ["precision_at_k", "recall_at_k", "f1_at_k"]
    quality_available = any(
        getattr(metrics[mode], field, "N/A") != "N/A"
        for mode in modes
        for field in quality_fields
    )
    axis.set_title("Evidence Retrieval Metrics")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1)
    axis.set_xticks(positions, [labels.get(mode, mode) for mode in modes], rotation=12)
    if quality_available:
        for offset, field, label in [(-width, quality_fields[0], "Precision@K"), (0, quality_fields[1], "Recall@K"), (width, quality_fields[2], "F1@K")]:
            values = [float(getattr(metrics[mode], field)) if getattr(metrics[mode], field, "N/A") != "N/A" else float("nan") for mode in modes]
            axis.bar([position + offset for position in positions], values, width=width, label=label)
        axis.legend(fontsize=8)
    else:
        axis.text(0.5, 0.5, "Not available in summary data", ha="center", va="center", transform=axis.transAxes, fontsize=11)
    axis.grid(axis="y", alpha=0.25)

    axis = axes[1, 0]
    for offset, field, label in [(-width, "retrieval_time_mean", "Retrieval"), (0, "generation_time_mean", "Generation"), (width, "total_time_mean", "Total")]:
        axis.bar([position + offset for position in positions], metric_values(field), width=width, label=label)
    axis.set_title("Runtime Cost")
    axis.set_ylabel("Seconds")
    axis.set_xticks(positions, [labels.get(mode, mode) for mode in modes], rotation=12)
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.25)

    axis = axes[1, 1]
    x_values = metric_values("document_count_mean")
    y_values = metric_values("cci")
    axis.scatter(x_values, y_values, s=130, c=colors[:len(modes)], edgecolors="white", linewidths=1.2)
    annotation_offsets = [(6, 6), (-62, -18), (6, 8)]
    for index, (mode, x_value, y_value) in enumerate(zip(modes, x_values, y_values)):
        axis.annotate(labels.get(mode, mode), (x_value, y_value), xytext=annotation_offsets[index], textcoords="offset points", fontsize=9)
    axis.set_title("Evidence Coverage vs Retrieval Size")
    axis.set_xlabel("Average Retrieved Documents")
    axis.set_ylabel("CCI")
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.25)

    fig.savefig(output_dir / "experiment_dashboard.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    save_bar("latency_comparison.png", "Latency Comparison", "Seconds", [metrics[m].total_time_mean for m in modes])
    save_bar("retrieved_documents.png", "Average Retrieved Documents", "Documents", [metrics[m].document_count_mean for m in modes])

    if not result_paths:
        return
    records = {
        mode: load_experiment_results(path)
        for mode, path in result_paths.items()
        if path.exists()
    }

    adaptive_records = records.get("adaptive", [])
    if adaptive_records:
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.scatter(
            [float(row.get("complexity_score", 0.0)) for row in adaptive_records],
            [float(row.get("selected_top_k", 0.0)) for row in adaptive_records],
            color="#d47d35",
        )
        axis.set_title("Complexity Score vs Selected Top-K")
        axis.set_xlabel("Complexity Score")
        axis.set_ylabel("Selected Top-K")
        axis.grid(alpha=0.3)
        fig.savefig(output_dir / "complexity_vs_top_k.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    confidence_records = records.get("adaptive_confidence", [])
    if confidence_records:
        final_scores = [float(row.get("final_confidence", 0.0)) for row in confidence_records]
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.hist(final_scores, bins=10, color="#3d8b69", edgecolor="white")
        axis.set_title("ACG-RAG Confidence Score Distribution")
        axis.set_xlabel("Final Confidence")
        axis.set_ylabel("Queries")
        fig.savefig(output_dir / "confidence_distribution.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        rate = sum(str(row.get("additional_retrieval", "")).lower() == "true" for row in confidence_records) / len(confidence_records)
        rounds = [float(row.get("retrieval_rounds", 1.0)) for row in confidence_records]
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.bar(["Additional Retrieval Rate", "Average Retrieval Rounds"], [rate, sum(rounds) / len(rounds)], color=["#c45b52", "#7b6ba8"])
        axis.set_title("ACG-RAG Retrieval Decision Metrics")
        axis.set_ylabel("Value")
        fig.savefig(output_dir / "retrieval_decisions.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    positions = list(range(len(modes)))
    axis.bar([value - 0.2 for value in positions], [metrics[m].retrieval_time_mean for m in modes], width=0.2, label="Retrieval")
    axis.bar(positions, [metrics[m].generation_time_mean for m in modes], width=0.2, label="Generation")
    axis.bar([value + 0.2 for value in positions], [metrics[m].total_time_mean for m in modes], width=0.2, label="Total")
    axis.set_xticks(positions, [labels.get(mode, mode) for mode in modes])
    axis.set_title("Overall Experimental Comparison")
    axis.set_ylabel("Seconds")
    axis.legend()
    fig.savefig(output_dir / "overall_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Plots saved to {output_dir}")
