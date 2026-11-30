"""Evaluation metrics and reporting for RAG experiment comparisons."""

import csv
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


@dataclass(frozen=True)
class ExperimentMetrics:
    """Single-experiment summary metrics."""

    model_mode: str
    retrieval_time_mean: float
    generation_time_mean: float
    total_time_mean: float
    retrieval_time_std: float
    generation_time_std: float
    total_time_std: float
    document_count_mean: float
    document_count_std: float
    query_count: int
    complexity_score_mean: Optional[float] = None
    selected_top_k_mean: Optional[float] = None
    initial_confidence_mean: Optional[float] = None
    final_confidence_mean: Optional[float] = None
    additional_retrieval_rate: Optional[float] = None
    retrieval_rounds_mean: Optional[float] = None
    confidence_gain_mean: Optional[float] = None
    confidence_improvement_rate_mean: Optional[float] = None
    complexity_k_correlation: Optional[float] = None
    answer_accuracy: str = "N/A"
    precision_at_k: str = "N/A"
    recall_at_k: str = "N/A"
    f1_at_k: str = "N/A"
    arda: Optional[float] = None
    cci: Optional[float] = None
    faithfulness: str = "N/A"
    hallucination_rate: str = "N/A"
    retrieval_reduction_rate: Optional[float] = None
    retrieval_overhead: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_metrics(results: List[Dict[str, Any]]) -> Optional[ExperimentMetrics]:
    """Compute summary statistics from a list of experiment records."""
    if not results:
        return None

    mode = results[0].get("model_mode", "unknown")
    retrieval_times = [float(r.get("retrieval_time", 0.0)) for r in results]
    generation_times = [r.get("generation_time", 0.0) for r in results]
    total_times = [r.get("total_time", 0.0) for r in results]
    doc_counts = [float(r.get("retrieved_document_count", 0)) for r in results]

    def mean_std(values: List[float]) -> tuple[float, float]:
        if not values:
            return 0.0, 0.0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / max(1, len(values) - 1)
        std = variance ** 0.5
        return mean, std

    ret_mean, ret_std = mean_std(retrieval_times)
    gen_mean, gen_std = mean_std(generation_times)
    total_mean, total_std = mean_std(total_times)
    doc_mean, doc_std = mean_std(doc_counts)

    return ExperimentMetrics(
        model_mode=mode,
        retrieval_time_mean=ret_mean,
        generation_time_mean=gen_mean,
        total_time_mean=total_mean,
        retrieval_time_std=ret_std,
        generation_time_std=gen_std,
        total_time_std=total_std,
        document_count_mean=doc_mean,
        document_count_std=doc_std,
        query_count=len(results),
        complexity_score_mean=_optional_mean(results, "complexity_score"),
        selected_top_k_mean=_optional_mean(results, "selected_top_k"),
        initial_confidence_mean=_optional_mean(results, "initial_confidence"),
        final_confidence_mean=_optional_mean(results, "final_confidence"),
        additional_retrieval_rate=_optional_rate(results, "additional_retrieval"),
        retrieval_rounds_mean=_optional_mean(results, "retrieval_rounds"),
        confidence_gain_mean=_optional_mean(results, "confidence_gain"),
        confidence_improvement_rate_mean=_optional_mean(results, "confidence_improvement_rate"),
        complexity_k_correlation=_correlation(results, "complexity_score", "selected_top_k"),
        arda=_optional_mean(results, "arda"),
        cci=_optional_mean(results, "cci"),
    )


def _optional_mean(results: List[Dict[str, Any]], field: str) -> Optional[float]:
    values = []
    for result in results:
        try:
            value = result[field]
            if value in (None, "", "N/A"):
                continue
            values.append(float(value))
        except (KeyError, TypeError, ValueError):
            pass
    return sum(values) / len(values) if values else None


def _optional_rate(results: List[Dict[str, Any]], field: str) -> Optional[float]:
    values = [str(result.get(field, "")).lower() for result in results]
    valid = [value for value in values if value in {"true", "false"}]
    return valid.count("true") / len(valid) if valid else None


def _correlation(results: List[Dict[str, Any]], x_field: str, y_field: str) -> Optional[float]:
    pairs = []
    for result in results:
        try:
            x = float(result[x_field])
            y = float(result[y_field])
            if math.isfinite(x) and math.isfinite(y):
                pairs.append((x, y))
        except (KeyError, TypeError, ValueError):
            pass
    if len(pairs) < 2:
        return None
    mean_x = sum(pair[0] for pair in pairs) / len(pairs)
    mean_y = sum(pair[1] for pair in pairs) / len(pairs)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    denominator_x = sum((x - mean_x) ** 2 for x, _ in pairs)
    denominator_y = sum((y - mean_y) ** 2 for _, y in pairs)
    denominator = (denominator_x * denominator_y) ** 0.5
    return numerator / denominator if denominator else None


def _coerce_float(value: Any) -> Optional[float]:
    if value is None or value == "" or value == "N/A":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_document_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    return re.sub(r"\s+", " ", text)


def _extract_relevant_document_ids(metadata: Mapping[str, Any]) -> set[int]:
    sentence_keys = metadata.get("all_relevant_sentence_keys") or metadata.get("all_utilized_sentence_keys")
    if not isinstance(sentence_keys, (list, tuple, set)):
        return set()

    relevant_docs: set[int] = set()
    for key in sentence_keys:
        if not isinstance(key, str):
            continue
        match = re.match(r"^(\d+)", key.strip())
        if match:
            relevant_docs.add(int(match.group(1)))
    return relevant_docs


def compute_ragbench_support_metrics(
    retrieved_documents: Sequence[str],
    source_documents: Sequence[str],
    ground_truth: Optional[Mapping[str, Any]] = None,
    selected_top_k: Optional[int] = None,
) -> Dict[str, Optional[float]]:
    """Compute retrieval adequacy and context coverage from RAGBench support evidence."""
    if not ground_truth:
        return {"arda": None, "cci": None, "k_ideal": None}

    relevant_docs = _extract_relevant_document_ids(ground_truth)
    if not relevant_docs:
        return {"arda": None, "cci": None, "k_ideal": None}

    seen_retrieved = {_normalize_document_text(text) for text in retrieved_documents}
    retrieved_doc_indices = {
        index
        for index, doc in enumerate(source_documents)
        if _normalize_document_text(doc) in seen_retrieved
    }
    if not retrieved_doc_indices and retrieved_documents:
        for index, doc in enumerate(source_documents):
            if _normalize_document_text(doc) in seen_retrieved:
                retrieved_doc_indices.add(index)

    k_ideal = len(relevant_docs)
    coverage = len(relevant_docs & retrieved_doc_indices) / k_ideal if k_ideal else 0.0
    k_used = selected_top_k if selected_top_k is not None else max(len(retrieved_documents), len(retrieved_doc_indices))
    if k_used <= 0 or k_ideal <= 0:
        arda = None
    else:
        arda = max(0.0, 1.0 - abs(k_used - k_ideal) / max(k_used, k_ideal))

    return {
        "arda": arda,
        "cci": min(1.0, max(0.0, coverage)),
        "k_ideal": float(k_ideal),
    }


def compute_terminal_quality_metrics(
    reference_answer: str,
    generated_answer: str,
    retrieved_documents: Sequence[str],
    source_documents: Sequence[str],
    ground_truth: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Optional[float]]:
    """Compute answer and retrieval quality metrics for terminal-only reporting."""
    token_pattern = re.compile(r"[A-Za-z0-9]+")

    def tokens(text: str) -> List[str]:
        return token_pattern.findall(str(text or "").lower())

    reference_tokens = tokens(reference_answer)
    generated_tokens = tokens(generated_answer)
    reference_set = set(reference_tokens)
    generated_set = set(generated_tokens)

    if not generated_tokens or not reference_tokens:
        answer_accuracy = None
    else:
        overlap = len(reference_set & generated_set)
        precision = overlap / len(generated_set) if generated_set else 0.0
        recall = overlap / len(reference_set) if reference_set else 0.0
        answer_accuracy = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

    support_metrics = compute_ragbench_support_metrics(
        retrieved_documents=retrieved_documents,
        source_documents=source_documents,
        ground_truth=ground_truth,
    )
    relevant_docs = _extract_relevant_document_ids(ground_truth or {})
    normalized_retrieved = {_normalize_document_text(text) for text in retrieved_documents}
    retrieved_indices = {
        index
        for index, document in enumerate(source_documents)
        if _normalize_document_text(document) in normalized_retrieved
    }
    true_positives = len(relevant_docs & retrieved_indices)
    retrieval_precision = (
        true_positives / len(retrieved_indices) if retrieved_indices else None
    )
    retrieval_recall = (
        true_positives / len(relevant_docs) if relevant_docs else None
    )
    retrieval_f1 = (
        2 * retrieval_precision * retrieval_recall / (retrieval_precision + retrieval_recall)
        if retrieval_precision is not None
        and retrieval_recall is not None
        and retrieval_precision + retrieval_recall
        else None
    )

    context_tokens = set(tokens(" ".join(retrieved_documents)))
    content_tokens = generated_set - {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
        "were", "with",
    }
    faithfulness = (
        len(content_tokens & context_tokens) / len(content_tokens)
        if content_tokens
        else None
    )

    return {
        "answer_accuracy": answer_accuracy,
        "precision_at_k": retrieval_precision,
        "recall_at_k": retrieval_recall,
        "f1_at_k": retrieval_f1,
        "faithfulness": faithfulness,
        "hallucination_rate": 1.0 - faithfulness if faithfulness is not None else None,
        "arda": support_metrics.get("arda"),
        "cci": support_metrics.get("cci"),
    }


def load_experiment_results(csv_path: Path) -> List[Dict[str, Any]]:
    """Load and parse experiment results from CSV."""
    if not csv_path.exists():
        return []

    results = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for field in [
                "retrieval_time",
                "generation_time",
                "total_time",
                "retrieved_document_count",
                "complexity_score",
                "initial_confidence",
                "initial_document_count",
                "final_confidence",
                "selected_top_k",
                "semantic_similarity",
                "evidence_coverage",
                "retrieval_consistency",
                "document_diversity",
                "retrieval_rounds",
                "confidence_gain",
                "confidence_improvement_rate",
                "arda",
                "cci",
            ]:
                if field in row and row[field]:
                    coerced = _coerce_float(row[field])
                    if coerced is not None:
                        row[field] = coerced
            results.append(row)
    return results


def compare_experiment_modes(
    baseline_path: Path,
    adaptive_path: Path,
    confidence_path: Optional[Path] = None,
) -> Dict[str, ExperimentMetrics]:
    """Load and compute metrics for all available experiment modes."""
    comparison = {}
    for mode, path in [
        ("baseline", baseline_path),
        ("adaptive", adaptive_path),
        ("adaptive_confidence", confidence_path),
    ]:
        if path and path.exists():
            results = load_experiment_results(path)
            metrics = compute_metrics(results)
            if metrics:
                comparison[mode] = metrics
    baseline = comparison.get("baseline")
    if baseline:
        for mode, metrics in list(comparison.items()):
            if mode == "baseline":
                continue
            reduction = (
                1.0 - metrics.document_count_mean / baseline.document_count_mean
                if baseline.document_count_mean
                else None
            )
            overhead = (
                metrics.retrieval_time_mean - comparison["adaptive"].retrieval_time_mean
                if mode == "adaptive_confidence" and "adaptive" in comparison
                else None
            )
            comparison[mode] = replace(
                metrics,
                retrieval_reduction_rate=reduction,
                retrieval_overhead=overhead,
            )
    return comparison
