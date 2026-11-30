"""Interactive ACG-RAG application entry point."""

import argparse
import time

from config import (
	CONFIDENCE_THRESHOLD,
	GENERATION_MODEL,
	INSUFFICIENT_EVIDENCE_MESSAGE,
	INTERACTIVE_CONTEXT_CHARS,
	LLM_MAX_INPUT_TOKENS,
	LLM_MAX_NEW_TOKENS,
	LLM_TEMPERATURE,
)
from src.chunking import chunk_documents
from src.confidence_scorer import ConfidenceGuidedRetriever
from src.data_loader import load_local_documents
from src.embeddings import EmbeddingGenerator
from src.generator import HuggingFaceGenerator
from src.vector_store import FaissVectorStore


def _print_report(query, retrieval, answer, retrieval_time, generation_time, debug):
	adaptive = retrieval.adaptive_result
	features = adaptive.query_features
	threshold = CONFIDENCE_THRESHOLD
	print("\n" + "=" * 60)
	print("                         ACG-RAG")
	print("=" * 60)
	print(f"\nQuery:\n> {query}")
	print("\nQUERY ANALYSIS\n" + "-" * 60)
	print(f"Complexity Score : {adaptive.complexity_score:.2f}")
	print(f"Complexity Level : {adaptive.complexity_level}")
	print(f"Selected Top-K  : {adaptive.selected_top_k}")
	print("\nRETRIEVAL\n" + "-" * 60)
	print(f"Documents Retrieved : {len(adaptive.results)}")
	print(f"Retrieval Time      : {retrieval_time:.3f} sec")
	print("\nCONFIDENCE\n" + "-" * 60)
	print(f"Semantic Similarity : {retrieval.final_components.semantic_similarity:.2f}")
	print(f"Evidence Coverage   : {retrieval.final_components.evidence_coverage:.2f}")
	print(f"Consistency         : {retrieval.final_components.retrieval_consistency:.2f}")
	print(f"Diversity           : {retrieval.final_components.document_diversity:.2f}")
	print(f"\nInitial Confidence  : {retrieval.initial_confidence:.2f}")
	print(f"Final Confidence    : {retrieval.final_confidence:.2f}")
	print(f"Threshold           : {threshold:.2f}")
	decision = "SUFFICIENT" if retrieval.final_confidence >= threshold else "INSUFFICIENT EVIDENCE"
	print(f"Decision            : {decision}")
	print(f"Additional Retrieval: {'YES' if retrieval.additional_retrieval else 'NO'}")
	print(f"Retrieval Rounds    : {retrieval.retrieval_rounds}")
	print("\nANSWER\n" + "-" * 60)
	print(answer or "The generator returned no answer.")
	print("\nRESULT\n" + "-" * 60)
	print(f"Confidence       : {retrieval.final_confidence:.2f}")
	print(f"Documents Used   : {len(retrieval.results)}")
	print(f"Retrieval Rounds : {retrieval.retrieval_rounds}")
	print(f"Generation Time  : {generation_time:.3f} sec")
	print(f"Total Time       : {retrieval_time + generation_time:.3f} sec")
	if debug:
		print("\nDEBUG FEATURES")
		print(features.as_dict())
		print("Retrieval scores:", [round(result.score, 4) for result in retrieval.results])
		print("Retrieved chunks:")
		for index, result in enumerate(retrieval.results, 1):
			print(f"[{index}] {result.chunk.text}")


def run_interactive(debug: bool = False) -> None:
	"""Load resources once, then serve repeated interactive ACG-RAG queries."""
	try:
		startup_start = time.perf_counter()
		documents = load_local_documents()
		chunks = chunk_documents(documents)
		embedding_generator = EmbeddingGenerator()
		embeddings = embedding_generator.encode([chunk.text for chunk in chunks])
		vector_store = FaissVectorStore(embedding_generator.embedding_dimension)
		vector_store.add(chunks, embeddings)
		generator = HuggingFaceGenerator(
			model_name=GENERATION_MODEL,
			max_new_tokens=LLM_MAX_NEW_TOKENS,
			temperature=LLM_TEMPERATURE,
			max_input_tokens=LLM_MAX_INPUT_TOKENS,
			max_context_chars=INTERACTIVE_CONTEXT_CHARS,
		)
		startup_time = time.perf_counter() - startup_start
		retriever = ConfidenceGuidedRetriever(embedding_generator, vector_store)
	except Exception as error:
		print(f"Unable to initialize ACG-RAG: {error}")
		return

	print("=" * 60)
	print("                         ACG-RAG")
	print("Adaptive Confidence-Guided Retrieval-Augmented Generation")
	print("\nInteractive Mode")
	print("Enter your own question below.")
	print("Type 'exit' to quit.")
	print(f"Startup / Model Load Time: {startup_time:.2f} sec")
	print("=" * 60)
	while True:
		try:
			query = input("\nEnter your question:\n> ").strip()
		except (EOFError, KeyboardInterrupt):
			print("\nExiting.")
			return
		if not query:
			print("Please enter a non-empty question.")
			continue
		if query.lower() == "exit":
			print("Goodbye.")
			return
		try:
			retrieval_start = time.perf_counter()
			retrieval = retriever.retrieve(query)
			retrieval_time = time.perf_counter() - retrieval_start
			generation_start = time.perf_counter()
			if retrieval.final_confidence < CONFIDENCE_THRESHOLD:
				answer = INSUFFICIENT_EVIDENCE_MESSAGE
				generation_time = 0.0
			else:
				answer = generator.generate(query, retrieval.results)
				generation_time = time.perf_counter() - generation_start
			_print_report(query, retrieval, answer, retrieval_time, generation_time, debug)
		except Exception as error:
			print(f"Unable to process query: {error}")
		try:
			again = input("\nAsk another question? (y/n): ").strip().lower()
		except (EOFError, KeyboardInterrupt):
			return
		if again not in {"y", "yes"}:
			print("Goodbye.")
			return


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Interactive ACG-RAG")
	parser.add_argument("--debug", action="store_true", help="show detailed retrieval diagnostics")
	args = parser.parse_args()
	run_interactive(debug=args.debug)
