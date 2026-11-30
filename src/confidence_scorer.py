"""Multi-factor retrieval confidence scoring for retrieved evidence."""

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Sequence

from config import (
	ADDITIONAL_RETRIEVAL_FACTOR,
	CONFIDENCE_THRESHOLD,
	CONFIDENCE_WEIGHTS,
	MAX_RETRIEVAL_ROUNDS,
)

from .adaptive_retriever import AdaptiveRetriever, AdaptiveRetrievalResult
from .embeddings import EmbeddingGenerator
from .vector_store import SearchResult
from .vector_store import FaissVectorStore


QUERY_STOPWORDS = {
	"a", "an", "and", "are", "as", "at", "be", "by", "does", "for",
	"from", "how", "in", "is", "it", "of", "on", "or", "the", "to",
	"what", "when", "where", "which", "who", "why", "with",
}


@dataclass(frozen=True)
class ConfidenceComponents:
	"""Normalized evidence signals used by the confidence score."""

	semantic_similarity: float
	evidence_coverage: float
	retrieval_consistency: float
	document_diversity: float

	def as_dict(self) -> Dict[str, float]:
		return asdict(self)


@dataclass(frozen=True)
class ConfidenceResult:
	"""Confidence output containing component values and aggregate score."""

	components: ConfidenceComponents
	confidence_score: float


@dataclass(frozen=True)
class ConfidenceGuidedRetrievalResult:
	"""Evidence and decision metadata for confidence-guided retrieval."""

	initial_confidence: float
	initial_document_count: int
	final_confidence: float
	final_components: ConfidenceComponents
	additional_retrieval: bool
	retrieval_rounds: int
	results: List[SearchResult]
	adaptive_result: AdaptiveRetrievalResult


def _bounded_score(value: float) -> float:
	return max(0.0, min(1.0, value))


def _query_terms(query: str) -> set[str]:
	return {
		token
		for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", query.lower())
		if token not in QUERY_STOPWORDS
	}


def _document_diversity(results: Sequence[SearchResult]) -> float:
	"""Measure content diversity with pairwise token Jaccard overlap."""
	if len(results) <= 1:
		return 1.0
	term_sets = [_query_terms(result.chunk.text) for result in results]
	overlaps = []
	for index, terms in enumerate(term_sets):
		for other_terms in term_sets[index + 1 :]:
			union = terms | other_terms
			overlaps.append(len(terms & other_terms) / len(union) if union else 0.0)
	return _bounded_score(1.0 - (sum(overlaps) / len(overlaps)))


def _calculate_components(
	query: str, results: Sequence[SearchResult]
) -> ConfidenceComponents:
	if not results:
		return ConfidenceComponents(0.0, 0.0, 0.0, 0.0)

	distances = [max(0.0, result.score) for result in results]
	semantic_similarity = sum(1.0 / (1.0 + distance) for distance in distances) / len(
		distances
	)
	terms = _query_terms(query)
	retrieved_terms = _query_terms(
		" ".join(result.chunk.text for result in results)
	)
	evidence_coverage = (
		len(terms.intersection(retrieved_terms)) / len(terms) if terms else 0.0
	)
	mean_distance = sum(distances) / len(distances)
	spread = sum(abs(distance - mean_distance) for distance in distances) / len(
		distances
	)
	retrieval_consistency = 1.0 / (1.0 + (spread / (mean_distance + 1e-12)))
	document_diversity = _document_diversity(results)

	return ConfidenceComponents(
		semantic_similarity=_bounded_score(semantic_similarity),
		evidence_coverage=_bounded_score(evidence_coverage),
		retrieval_consistency=_bounded_score(retrieval_consistency),
		document_diversity=_bounded_score(document_diversity),
	)


def calculate_confidence_score(
	components: ConfidenceComponents,
	weights: Mapping[str, float] = CONFIDENCE_WEIGHTS,
) -> float:
	"""Combine normalized evidence signals using configurable weights."""
	values = {
		"similarity": components.semantic_similarity,
		"coverage": components.evidence_coverage,
		"consistency": components.retrieval_consistency,
		"diversity": components.document_diversity,
	}
	if set(weights) != set(values):
		raise ValueError("weights must contain exactly the four confidence factors.")
	if any(weight < 0 for weight in weights.values()):
		raise ValueError("confidence weights cannot be negative.")
	weight_total = sum(weights.values())
	if weight_total <= 0:
		raise ValueError("at least one confidence weight must be greater than zero.")
	return _bounded_score(
		sum(weights[name] * values[name] for name in values) / weight_total
	)


def score_retrieval_confidence(
	query: str,
	results: Sequence[SearchResult],
	weights: Mapping[str, float] = CONFIDENCE_WEIGHTS,
) -> ConfidenceResult:
	"""Score retrieved evidence without relying on raw FAISS distance alone."""
	if not query.strip():
		raise ValueError("query must not be empty.")
	components = _calculate_components(query, results)
	return ConfidenceResult(
		components=components,
		confidence_score=calculate_confidence_score(components, weights),
	)


class ConfidenceGuidedRetriever:
	"""Add one or more bounded retrieval rounds when evidence is insufficient."""

	def __init__(
		self,
		embedding_generator: EmbeddingGenerator,
		vector_store: FaissVectorStore,
		confidence_threshold: float = CONFIDENCE_THRESHOLD,
		max_retrieval_rounds: int = MAX_RETRIEVAL_ROUNDS,
		additional_retrieval_factor: int = ADDITIONAL_RETRIEVAL_FACTOR,
		weights: Optional[Mapping[str, float]] = None,
	) -> None:
		if not 0.0 <= confidence_threshold <= 1.0:
			raise ValueError("confidence_threshold must be between zero and one.")
		if max_retrieval_rounds <= 0:
			raise ValueError("max_retrieval_rounds must be greater than zero.")
		if additional_retrieval_factor <= 1:
			raise ValueError("additional_retrieval_factor must be greater than one.")
		self.adaptive_retriever = AdaptiveRetriever(
			embedding_generator, vector_store, weights=weights
		)
		self.confidence_threshold = confidence_threshold
		self.max_retrieval_rounds = max_retrieval_rounds
		self.additional_retrieval_factor = additional_retrieval_factor
		self.weights = weights or CONFIDENCE_WEIGHTS

	def retrieve(self, query: str) -> ConfidenceGuidedRetrievalResult:
		"""Retrieve initially, then expand evidence only while below threshold."""
		adaptive_result = self.adaptive_retriever.retrieve(query)
		results = list(adaptive_result.results)
		initial_score = score_retrieval_confidence(query, results, self.weights)
		initial_confidence = initial_score.confidence_score
		final_confidence = initial_confidence
		final_components = initial_score.components
		additional_retrieval = False
		retrieval_rounds = 1

		while (
			final_confidence < self.confidence_threshold
			and retrieval_rounds < self.max_retrieval_rounds
		):
			additional_retrieval = True
			retrieval_rounds += 1
			query_embedding = self.adaptive_retriever.embedding_generator.encode_query(query)
			expanded_top_k = adaptive_result.selected_top_k * (
				self.additional_retrieval_factor ** (retrieval_rounds - 1)
			)
			expanded_results = self.adaptive_retriever.vector_store.search(
				query_embedding, top_k=expanded_top_k
			)
			results = self._merge_unique_results(results, expanded_results)
			final_score = score_retrieval_confidence(query, results, self.weights)
			final_confidence = final_score.confidence_score
			final_components = final_score.components

		return ConfidenceGuidedRetrievalResult(
			initial_confidence=initial_confidence,
			initial_document_count=len(adaptive_result.results),
			final_confidence=final_confidence,
			final_components=final_components,
			additional_retrieval=additional_retrieval,
			retrieval_rounds=retrieval_rounds,
			results=results,
			adaptive_result=adaptive_result,
		)

	@staticmethod
	def _merge_unique_results(
		initial_results: Sequence[SearchResult],
		expanded_results: Sequence[SearchResult],
	) -> List[SearchResult]:
		merged: List[SearchResult] = []
		seen_ids: set[str] = set()
		for result in [*initial_results, *expanded_results]:
			if result.chunk.chunk_id not in seen_ids:
				seen_ids.add(result.chunk.chunk_id)
				merged.append(result)
		return sorted(merged, key=lambda result: result.score)
