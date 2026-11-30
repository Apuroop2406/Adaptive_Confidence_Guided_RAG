"""Run the reproducible fixed-K baseline RAG experiment."""

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from config import (
	BASELINE_TOP_K,
	LLM_MAX_INPUT_TOKENS,
	LLM_MAX_NEW_TOKENS,
	LLM_MODEL_NAME,
	LLM_TEMPERATURE,
)
from src.baseline_rag import BaselineRetriever
from src.chunking import chunk_documents
from src.data_loader import DEFAULT_LOCAL_PATH, load_documents
from src.embeddings import EmbeddingGenerator
from src.evaluation import compute_ragbench_support_metrics
from src.generator import HuggingFaceGenerator
from src.vector_store import FaissVectorStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "results" / "baseline_results.csv"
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
	"query_features",
	"retrieved_documents",
	"retrieval_scores",
	"initial_confidence",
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
	"generated_answer",
	"retrieval_time",
	"generation_time",
	"total_time",
	"retrieved_document_count",
]


def build_baseline_components() -> tuple[BaselineRetriever, HuggingFaceGenerator]:
	"""Build the complete baseline index and its fixed-K generator."""
	documents = load_documents(local_path=DEFAULT_LOCAL_PATH)
	chunks = chunk_documents(documents)
	embedding_generator = EmbeddingGenerator()
	embeddings = embedding_generator.encode([chunk.text for chunk in chunks])
	vector_store = FaissVectorStore(embedding_generator.embedding_dimension)
	vector_store.add(chunks, embeddings)
	return (
		BaselineRetriever(embedding_generator, vector_store, top_k=BASELINE_TOP_K),
		HuggingFaceGenerator(
			model_name=LLM_MODEL_NAME,
			max_new_tokens=LLM_MAX_NEW_TOKENS,
			temperature=LLM_TEMPERATURE,
			max_input_tokens=LLM_MAX_INPUT_TOKENS,
		),
	)


def run_baseline(
	query: str = DEFAULT_QUERY,
	output_path: Path = DEFAULT_RESULTS_PATH,
	retriever: Optional[BaselineRetriever] = None,
	generator: Optional[HuggingFaceGenerator] = None,
	ground_truth: Optional[Dict[str, Any]] = None,
	source_documents: Optional[list[str]] = None,
) -> Dict[str, Any]:
	"""Retrieve, generate, time, and persist one baseline query result."""
	if retriever is None or generator is None:
		retriever, generator = build_baseline_components()

	start_time = time.perf_counter()
	retrieval_start = time.perf_counter()
	results = retriever.retrieve(query)
	retrieval_time = time.perf_counter() - retrieval_start

	generation_start = time.perf_counter()
	answer = generator.generate(query, results)
	generation_time = time.perf_counter() - generation_start
	retrieved_documents = [item.chunk.text for item in results]
	total_time = time.perf_counter() - start_time
	support_metrics = compute_ragbench_support_metrics(
		retrieved_documents=retrieved_documents,
		source_documents=source_documents or retrieved_documents,
		ground_truth=ground_truth,
		selected_top_k=retriever.top_k,
	)

	record = {
		"query": query,
		"model_mode": "baseline",
		"query_length": len(query.split()),
		"reasoning_score": None,
		"comparison_score": None,
		"entity_score": None,
		"multi_part_score": None,
		"complexity_score": None,
		"complexity_level": "NOT_APPLICABLE",
		"selected_top_k": retriever.top_k,
		"query_features": None,
		"retrieved_documents": json.dumps(
			[result.chunk.text for result in results], ensure_ascii=True
		),
		"retrieval_scores": json.dumps([result.score for result in results]),
		"initial_confidence": None,
		"semantic_similarity": None,
		"evidence_coverage": None,
		"retrieval_consistency": None,
		"document_diversity": None,
		"final_confidence": None,
		"confidence_threshold": None,
		"confidence_decision": "NOT_APPLICABLE",
		"additional_retrieval": False,
		"retrieval_rounds": 1,
		"additional_retrieval_used": False,
		"baseline_top_k": retriever.top_k,
		"min_top_k": 3,
		"max_top_k": 8,
		"additional_retrieval_rate": 0.0,
		"confidence_gain": None,
		"confidence_improvement_rate": None,
		"retrieval_overhead": None,
		"retrieval_reduction_rate": 0.0,
		"precision_at_k": "N/A",
		"recall_at_k": "N/A",
		"f1_at_k": "N/A",
		"arda": support_metrics.get("arda"),
		"cci": support_metrics.get("cci"),
		"faithfulness": "N/A",
		"hallucination_rate": "N/A",
		"generated_answer": answer,
		"retrieval_time": retrieval_time,
		"generation_time": generation_time,
		"total_time": total_time,
		"retrieved_document_count": len(results),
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
	result = run_baseline()
	print(json.dumps(result, indent=2, ensure_ascii=True))
