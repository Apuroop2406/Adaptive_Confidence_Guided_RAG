"""Run the adaptive-plus-confidence RAG experiment."""

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from config import (
	CONFIDENCE_THRESHOLD,
	INSUFFICIENT_EVIDENCE_MESSAGE,
	LLM_MAX_INPUT_TOKENS,
	LLM_MAX_NEW_TOKENS,
	LLM_MODEL_NAME,
	LLM_TEMPERATURE,
)
from src.chunking import chunk_documents
from src.confidence_scorer import (
	ConfidenceGuidedRetriever,
	ConfidenceGuidedRetrievalResult,
)
from src.data_loader import DEFAULT_LOCAL_PATH, load_documents
from src.embeddings import EmbeddingGenerator
from src.evaluation import compute_ragbench_support_metrics
from src.generator import HuggingFaceGenerator
from src.vector_store import FaissVectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "results" / "confidence_results.csv"
DEFAULT_QUERY = "What is Retrieval-Augmented Generation?"

RESULT_FIELDS = [
	"query",
	"model_mode",
	"query_length",
	"reasoning_score",
	"comparison_score",
	"entity_score",
	"multi_part_score",
	"complexity_score",
	"complexity_level",
	"selected_top_k",
	"retrieval_scores",
	"initial_confidence",
	"initial_document_count",
	"semantic_similarity",
	"evidence_coverage",
	"retrieval_consistency",
	"document_diversity",
	"final_confidence",
	"confidence_threshold",
	"confidence_decision",
	"additional_retrieval",
	"retrieval_rounds",
	"additional_retrieval_used",
	"baseline_top_k",
	"min_top_k",
	"max_top_k",
	"additional_retrieval_rate",
	"confidence_gain",
	"confidence_improvement_rate",
	"retrieval_overhead",
	"retrieval_reduction_rate",
	"precision_at_k",
	"recall_at_k",
	"f1_at_k",
	"arda",
	"cci",
	"faithfulness",
	"hallucination_rate",
	"retrieved_documents",
	"generated_answer",
	"retrieval_time",
	"generation_time",
	"total_time",
	"retrieved_document_count",
]


def build_confidence_components() -> tuple[
	ConfidenceGuidedRetriever, HuggingFaceGenerator
]:
	"""Build the adaptive index and confidence-aware grounded generator."""
	documents = load_documents(local_path=DEFAULT_LOCAL_PATH)
	chunks = chunk_documents(documents)
	embedding_generator = EmbeddingGenerator()
	embeddings = embedding_generator.encode([chunk.text for chunk in chunks])
	vector_store = FaissVectorStore(embedding_generator.embedding_dimension)
	vector_store.add(chunks, embeddings)
	return (
		ConfidenceGuidedRetriever(embedding_generator, vector_store),
		HuggingFaceGenerator(
			model_name=LLM_MODEL_NAME,
			max_new_tokens=LLM_MAX_NEW_TOKENS,
			temperature=LLM_TEMPERATURE,
			max_input_tokens=LLM_MAX_INPUT_TOKENS,
		),
	)


def run_confidence(
	query: str = DEFAULT_QUERY,
	output_path: Path = DEFAULT_RESULTS_PATH,
	retriever: Optional[ConfidenceGuidedRetriever] = None,
	generator: Optional[HuggingFaceGenerator] = None,
	ground_truth: Optional[Dict[str, Any]] = None,
	source_documents: Optional[list[str]] = None,
) -> Dict[str, Any]:
	"""Run confidence-aware retrieval, generation, timing, and result logging."""
	if retriever is None or generator is None:
		retriever, generator = build_confidence_components()

	start_time = time.perf_counter()
	retrieval_start = time.perf_counter()
	retrieval: ConfidenceGuidedRetrievalResult = retriever.retrieve(query)
	retrieval_time = time.perf_counter() - retrieval_start

	generation_start = time.perf_counter()
	if retrieval.final_confidence < getattr(
		retriever, "confidence_threshold", CONFIDENCE_THRESHOLD
	):
		answer = INSUFFICIENT_EVIDENCE_MESSAGE
		generation_time = 0.0
	else:
		answer = generator.generate(query, retrieval.results)
		generation_time = time.perf_counter() - generation_start
	retrieved_documents = [result.chunk.text for result in retrieval.results]
	total_time = time.perf_counter() - start_time
	support_metrics = compute_ragbench_support_metrics(
		retrieved_documents=retrieved_documents,
		source_documents=source_documents or retrieved_documents,
		ground_truth=ground_truth,
		selected_top_k=retrieval.adaptive_result.selected_top_k,
	)

	record = {
		"query": query,
		"model_mode": "adaptive_confidence",
		"query_length": retrieval.adaptive_result.query_features.query_length,
		"reasoning_score": retrieval.adaptive_result.query_features.reasoning_score,
		"comparison_score": retrieval.adaptive_result.query_features.comparison_score,
		"entity_score": retrieval.adaptive_result.query_features.entity_score,
		"multi_part_score": retrieval.adaptive_result.query_features.multi_part_score,
		"complexity_score": retrieval.adaptive_result.complexity_score,
		"complexity_level": retrieval.adaptive_result.complexity_level,
		"selected_top_k": retrieval.adaptive_result.selected_top_k,
		"retrieval_scores": json.dumps(
			[result.score for result in retrieval.results]
		),
		"initial_confidence": retrieval.initial_confidence,
		"initial_document_count": retrieval.initial_document_count,
		"semantic_similarity": retrieval.final_components.semantic_similarity,
		"evidence_coverage": retrieval.final_components.evidence_coverage,
		"retrieval_consistency": retrieval.final_components.retrieval_consistency,
		"document_diversity": retrieval.final_components.document_diversity,
		"final_confidence": retrieval.final_confidence,
		"confidence_threshold": (
			getattr(retriever, "confidence_threshold", CONFIDENCE_THRESHOLD)
		),
		"confidence_decision": (
			"SUFFICIENT"
			if retrieval.final_confidence
			>= getattr(retriever, "confidence_threshold", CONFIDENCE_THRESHOLD)
			else "INSUFFICIENT EVIDENCE"
		),
		"additional_retrieval": retrieval.additional_retrieval,
		"retrieval_rounds": retrieval.retrieval_rounds,
		"additional_retrieval_used": retrieval.additional_retrieval,
		"baseline_top_k": 5,
		"min_top_k": 3,
		"max_top_k": 8,
		"additional_retrieval_rate": None,
		"confidence_gain": retrieval.final_confidence - retrieval.initial_confidence,
		"confidence_improvement_rate": (
			(retrieval.final_confidence - retrieval.initial_confidence) / retrieval.initial_confidence
			if retrieval.initial_confidence else None
		),
		"retrieval_overhead": None,
		"retrieval_reduction_rate": None,
		"precision_at_k": "N/A",
		"recall_at_k": "N/A",
		"f1_at_k": "N/A",
		"arda": support_metrics.get("arda"),
		"cci": support_metrics.get("cci"),
		"faithfulness": "N/A",
		"hallucination_rate": "N/A",
		"retrieved_documents": json.dumps(
			[result.chunk.text for result in retrieval.results], ensure_ascii=True
		),
		"generated_answer": answer,
		"retrieval_time": retrieval_time,
		"generation_time": generation_time,
		"total_time": total_time,
		"retrieved_document_count": len(retrieval.results),
	}
	_append_result(output_path, record)
	return record


def _append_result(output_path: Path, record: Dict[str, Any]) -> None:
	output_path.parent.mkdir(parents=True, exist_ok=True)
	write_header = not output_path.exists()
	with output_path.open("a", newline="", encoding="utf-8") as result_file:
		writer = csv.DictWriter(result_file, fieldnames=RESULT_FIELDS)
		if write_header:
			writer.writeheader()
		writer.writerow(record)


if __name__ == "__main__":
	result = run_confidence()
	print(json.dumps(result, indent=2, ensure_ascii=True))
