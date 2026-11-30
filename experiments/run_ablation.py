"""Run and report the three ACG-RAG ablation modes."""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from config import (
    BASELINE_TOP_K,
    DATASET_SOURCE,
    LLM_MAX_INPUT_TOKENS,
    LLM_MAX_NEW_TOKENS,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    RAGBENCH_LIMIT,
    RAGBENCH_SPLIT,
    RAGBENCH_SUBSET,
)
from experiments.run_adaptive import run_adaptive
from experiments.run_baseline import run_baseline
from experiments.run_confidence import run_confidence
from src.adaptive_retriever import AdaptiveRetriever
from src.baseline_rag import BaselineRetriever
from src.chunking import chunk_documents
from src.confidence_scorer import ConfidenceGuidedRetriever
from src.data_loader import (
    DEFAULT_LOCAL_PATH,
    load_documents,
    load_ragbench_examples,
)
from src.embeddings import EmbeddingGenerator
from src.evaluation import compare_experiment_modes, compute_terminal_quality_metrics
from src.generator import HuggingFaceGenerator
from src.plotting import create_research_plots
from src.vector_store import FaissVectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
BASELINE_CSV = RESULTS_DIR / "baseline_results.csv"
ADAPTIVE_CSV = RESULTS_DIR / "adaptive_results.csv"
CONFIDENCE_CSV = RESULTS_DIR / "confidence_results.csv"

DEVELOPMENT_QUERIES = [
    "What is RAG?",
    "What are the benefits of RAG?",
    "How does RAG reduce hallucination in language models?",
    "Compare RAG with fine-tuning and explain when each approach is preferable.",
    "What are the main components of RAG, how does retrieval work, and why does retrieval quality affect the final generated answer?",
]


def build_shared_components():
    """Build one index and one generator so modes share the same resources."""
    if DATASET_SOURCE == "ragbench":
        examples = load_ragbench_examples(
            subset=RAGBENCH_SUBSET, split=RAGBENCH_SPLIT, limit=RAGBENCH_LIMIT
        )
        documents = [document for example in examples for document in example.documents]
    else:
        examples = []
        documents = load_documents(local_path=DEFAULT_LOCAL_PATH)
    chunks = chunk_documents(documents)
    embedding_generator = EmbeddingGenerator()
    embeddings = embedding_generator.encode([chunk.text for chunk in chunks])
    vector_store = FaissVectorStore(embedding_generator.embedding_dimension)
    vector_store.add(chunks, embeddings)
    generator = HuggingFaceGenerator(
        model_name=LLM_MODEL_NAME,
        max_new_tokens=LLM_MAX_NEW_TOKENS,
        temperature=LLM_TEMPERATURE,
        max_input_tokens=LLM_MAX_INPUT_TOKENS,
    )
    return embedding_generator, vector_store, generator, examples


def _reset_result_files() -> None:
    """Ensure each ablation run produces a clean, non-mixed result set."""
    for path in (BASELINE_CSV, ADAPTIVE_CSV, CONFIDENCE_CSV):
        path.unlink(missing_ok=True)
    for plot in PLOTS_DIR.glob("*.png"):
        plot.unlink()


def _print_acg_report(query: str, adaptive: Dict[str, Any], confidence: Dict[str, Any]) -> None:
    """Print the research workflow for one query after final evidence is selected."""
    features = json.loads(adaptive["query_features"])
    decision = "SUFFICIENT" if confidence["final_confidence"] >= confidence["confidence_threshold"] else "INSUFFICIENT EVIDENCE"
    print("\n" + "=" * 60 + "\n                 ACG-RAG QUERY ANALYSIS\n" + "=" * 60)
    print(f"\nQuery:\n{query}\n\n" + "-" * 60 + "\nQUERY ANALYSIS\n" + "-" * 60)
    print(f"Query Length              : {len(query)} characters")
    print(f"Reasoning Indicator       : {features['reasoning_score']:.2f}")
    print(f"Comparison Indicator      : {features['comparison_score']:.2f}")
    print(f"Entity Indicator          : {features['entity_score']:.2f}")
    print(f"Multi-Part Indicator      : {features['multi_part_score']:.2f}")
    print(f"\nComplexity Score          : {adaptive['complexity_score']:.2f}")
    print(f"Complexity Level          : {adaptive['complexity_level']}")
    print(f"Selected Top-K            : {adaptive['selected_top_k']}")
    print(f"Actual Retrieved Documents: {adaptive['retrieved_document_count']}")
    print("\n" + "-" * 60 + "\nRETRIEVAL\n" + "-" * 60)
    print("Retrieval Method          : Adaptive FAISS Retrieval")
    print(f"Documents Retrieved       : {adaptive['retrieved_document_count']}")
    for index, score in enumerate(json.loads(adaptive["retrieval_scores"]), 1):
        print(f"Document {index} Score          : {score:.4f}")
    print(f"Retrieval Time            : {adaptive['retrieval_time']:.3f} sec")
    print("\n" + "-" * 60 + "\nCONFIDENCE EVALUATION\n" + "-" * 60)
    print(f"Semantic Similarity       : {confidence['semantic_similarity']:.2f}")
    print(f"Evidence Coverage         : {confidence['evidence_coverage']:.2f}")
    print(f"Retrieval Consistency     : {confidence['retrieval_consistency']:.2f}")
    print(f"Document Diversity        : {confidence['document_diversity']:.2f}")
    print(f"\nInitial Confidence        : {confidence['initial_confidence']:.2f}")
    print(f"Overall Confidence        : {confidence['final_confidence']:.2f}")
    print(f"Confidence Threshold      : {confidence['confidence_threshold']:.2f}")
    print(f"Decision                  : {decision}")
    print(f"Additional Retrieval      : {'YES' if confidence['additional_retrieval'] else 'NO'}")
    print(f"Retrieval Rounds          : {confidence['retrieval_rounds']}")
    print(f"Initial Documents         : {confidence['initial_document_count']}")
    print(f"Final Documents           : {confidence['retrieved_document_count']}")
    print("\n" + "-" * 60 + "\nGENERATED ANSWER\n" + "-" * 60)
    print(str(confidence["generated_answer"]).encode("ascii", errors="replace").decode("ascii"))
    print("\n" + "-" * 60 + "\nPERFORMANCE\n" + "-" * 60)
    print(f"Generation Time           : {confidence['generation_time']:.3f} sec")
    print(f"Total Time                : {confidence['total_time']:.3f} sec")


def _print_summary(
    metrics: Dict[str, Any],
    quality_metrics: Optional[Dict[str, Dict[str, float]]] = None,
) -> None:
    """Print a comparison summary without inventing unavailable quality metrics."""
    print("\n" + "=" * 60 + "\n                EXPERIMENT SUMMARY\n" + "=" * 60)
    for mode, metric in metrics.items():
        label = {
            "baseline": "Baseline RAG",
            "adaptive": "Adaptive RAG",
            "adaptive_confidence": "ACG-RAG",
        }.get(mode, mode.upper() + " RAG")
        print(f"\n{label}\n{'-' * 60}")
        print(f"Queries Evaluated         : {metric.query_count}")
        if metric.complexity_score_mean is not None:
            print(f"Average Complexity Score  : {metric.complexity_score_mean:.2f}")
        if metric.selected_top_k_mean is not None:
            print(f"Average Selected K        : {metric.selected_top_k_mean:.2f}")
        print(f"Average Documents         : {metric.document_count_mean:.2f}")
        if metric.initial_confidence_mean is not None:
            print(f"Average Initial Confidence: {metric.initial_confidence_mean:.2f}")
        if metric.final_confidence_mean is not None:
            print(f"Average Final Confidence  : {metric.final_confidence_mean:.2f}")
        if metric.additional_retrieval_rate is not None:
            print(f"Additional Retrieval Rate : {metric.additional_retrieval_rate * 100:.2f}%")
        if metric.retrieval_rounds_mean is not None:
            print(f"Average Retrieval Rounds  : {metric.retrieval_rounds_mean:.2f}")
        if metric.confidence_gain_mean is not None:
            print(f"Average Confidence Gain   : {metric.confidence_gain_mean:.2f}")
        if metric.retrieval_reduction_rate is not None:
            print(f"Retrieval Reduction Rate  : {metric.retrieval_reduction_rate * 100:.2f}%")
        if metric.retrieval_overhead is not None:
            print(f"Retrieval Overhead        : {metric.retrieval_overhead:.3f} sec")
        if metric.complexity_k_correlation is not None:
            print(f"Complexity-K Correlation  : {metric.complexity_k_correlation:.3f}")
        if metric.arda is not None:
            print(f"ARDA                      : {metric.arda:.3f}")
        if metric.cci is not None:
            print(f"CCI                       : {metric.cci:.3f}")
        quality = (quality_metrics or {}).get(mode, {})
        for field, label in [
            ("answer_accuracy", "Answer Accuracy"),
            ("precision_at_k", "Precision@K"),
            ("recall_at_k", "Recall@K"),
            ("f1_at_k", "F1@K"),
            ("faithfulness", "Faithfulness"),
            ("hallucination_rate", "Hallucination Rate"),
        ]:
            value = quality.get(field)
            if value is not None:
                suffix = "%" if field == "hallucination_rate" else ""
                display_value = value * 100 if suffix else value
                print(f"{label:<26}: {display_value:.3f}{suffix}")
        print(f"Average Retrieval Time    : {metric.retrieval_time_mean:.3f} sec")
        print(f"Average Generation Time   : {metric.generation_time_mean:.3f} sec")
        print(f"Average Total Time        : {metric.total_time_mean:.3f} sec")


def run_all_experiments(
    queries: Iterable[str] = (),
    generate_plots: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run clean baseline, adaptive, and ACG-RAG comparisons for each query."""
    _reset_result_files()
    embedding_generator, vector_store, generator, examples = build_shared_components()
    query_list = list(queries)
    if not query_list:
        query_list = [example.question for example in examples[:5]]
    if not query_list:
        query_list = DEVELOPMENT_QUERIES
    if not query_list:
        raise ValueError("At least one query is required.")
    baseline_retriever = BaselineRetriever(embedding_generator, vector_store, BASELINE_TOP_K)
    adaptive_retriever = AdaptiveRetriever(embedding_generator, vector_store)
    confidence_retriever = ConfidenceGuidedRetriever(embedding_generator, vector_store)

    example_lookup = {example.question: example for example in examples}
    terminal_quality: Dict[str, list[Dict[str, float]]] = {
        "baseline": [],
        "adaptive": [],
        "adaptive_confidence": [],
    }
    for query_number, query in enumerate(query_list, 1):
        print(f"\nProcessing query {query_number}/{len(query_list)}...")
        example = example_lookup.get(query)
        ground_truth = example.metadata if example else None
        source_documents = [doc.text for doc in example.documents] if example else None
        baseline = run_baseline(
            query,
            BASELINE_CSV,
            baseline_retriever,
            generator,
            ground_truth=ground_truth,
            source_documents=source_documents,
        )
        adaptive = run_adaptive(
            query,
            ADAPTIVE_CSV,
            adaptive_retriever,
            generator,
            ground_truth=ground_truth,
            source_documents=source_documents,
        )
        confidence = run_confidence(
            query,
            CONFIDENCE_CSV,
            confidence_retriever,
            generator,
            ground_truth=ground_truth,
            source_documents=source_documents,
        )
        if example and source_documents:
            for mode, record in [
                ("baseline", baseline),
                ("adaptive", adaptive),
                ("adaptive_confidence", confidence),
            ]:
                retrieved_documents = json.loads(record["retrieved_documents"])
                terminal_quality[mode].append(
                    compute_terminal_quality_metrics(
                        reference_answer=example.answer,
                        generated_answer=record["generated_answer"],
                        retrieved_documents=retrieved_documents,
                        source_documents=source_documents,
                        ground_truth=ground_truth,
                    )
                )
        if verbose:
            _print_acg_report(query, adaptive, confidence)

    metrics = compare_experiment_modes(BASELINE_CSV, ADAPTIVE_CSV, CONFIDENCE_CSV)
    quality_summary = {
        mode: {
            field: sum(item[field] for item in values if item.get(field) is not None)
            / sum(1 for item in values if item.get(field) is not None)
            for field in (
                "answer_accuracy",
                "precision_at_k",
                "recall_at_k",
                "f1_at_k",
                "faithfulness",
                "hallucination_rate",
            )
            if any(item.get(field) is not None for item in values)
        }
        for mode, values in terminal_quality.items()
    }
    if verbose:
        _print_summary(metrics, quality_summary)
    if generate_plots:
        create_research_plots(
            metrics,
            PLOTS_DIR,
            {
                "baseline": BASELINE_CSV,
                "adaptive": ADAPTIVE_CSV,
                "adaptive_confidence": CONFIDENCE_CSV,
            },
        )
    return {"metrics": {mode: metric.as_dict() for mode, metric in metrics.items()}}


if __name__ == "__main__":
    print(json.dumps(run_all_experiments()["metrics"], indent=2, ensure_ascii=True))
