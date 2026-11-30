from dataclasses import dataclass
from typing import List, Mapping, Optional

from config import (
	ADAPTIVE_TOP_K_HIGH,
	ADAPTIVE_TOP_K_LOW,
	ADAPTIVE_TOP_K_MEDIUM,
	ADAPTIVE_TOP_K_VERY_HIGH,
	COMPLEXITY_THRESHOLD_1,
	COMPLEXITY_THRESHOLD_2,
	COMPLEXITY_THRESHOLD_3,
	QUERY_COMPLEXITY_WEIGHTS,
	QUERY_LENGTH_NORMALIZATION_WORDS,
)

from .embeddings import EmbeddingGenerator
from .query_analyzer import QueryFeatures, analyze_query_complexity
from .vector_store import FaissVectorStore, SearchResult


@dataclass(frozen=True)
class AdaptiveRetrievalResult:

	query_features: QueryFeatures
	complexity_score: float
	complexity_level: str
	selected_top_k: int
	results: List[SearchResult]


class AdaptiveRetriever:

	def __init__(
		self,
		embedding_generator: EmbeddingGenerator,
		vector_store: FaissVectorStore,
		threshold_1: float = COMPLEXITY_THRESHOLD_1,
		threshold_2: float = COMPLEXITY_THRESHOLD_2,
		threshold_3: float = COMPLEXITY_THRESHOLD_3,
		top_k_low: int = ADAPTIVE_TOP_K_LOW,
		top_k_medium: int = ADAPTIVE_TOP_K_MEDIUM,
		top_k_high: int = ADAPTIVE_TOP_K_HIGH,
		top_k_very_high: int = ADAPTIVE_TOP_K_VERY_HIGH,
		weights: Optional[Mapping[str, float]] = None,
	) -> None:
		if not 0.0 <= threshold_1 < threshold_2 < threshold_3 <= 1.0:
			raise ValueError("thresholds must be strictly increasing within [0, 1].")
		if min(top_k_low, top_k_medium, top_k_high, top_k_very_high) <= 0:
			raise ValueError("adaptive top-k values must be greater than zero.")
		self.embedding_generator = embedding_generator
		self.vector_store = vector_store
		self.threshold_1 = threshold_1
		self.threshold_2 = threshold_2
		self.threshold_3 = threshold_3
		self.top_k_low = top_k_low
		self.top_k_medium = top_k_medium
		self.top_k_high = top_k_high
		self.top_k_very_high = top_k_very_high
		self.weights = weights or QUERY_COMPLEXITY_WEIGHTS

	def select_top_k(self, complexity_score: float) -> int:
		"""Map a normalized complexity score to the configured retrieval depth."""
		if not 0.0 <= complexity_score <= 1.0:
			raise ValueError("complexity_score must be between zero and one.")
		if complexity_score < self.threshold_1:
			return self.top_k_low
		if complexity_score < self.threshold_2:
			return self.top_k_medium
		if complexity_score < self.threshold_3:
			return self.top_k_high
		return self.top_k_very_high

	def get_complexity_level(self, complexity_score: float) -> str:
		"""Return the human-readable routing band for a normalized score."""
		if complexity_score < self.threshold_1:
			return "LOW"
		if complexity_score < self.threshold_2:
			return "MEDIUM"
		if complexity_score < self.threshold_3:
			return "HIGH"
		return "VERY HIGH"

	def retrieve(self, query: str) -> AdaptiveRetrievalResult:
		"""Analyze, route, and retrieve with a query-specific top-k value."""
		features, complexity_score = analyze_query_complexity(
			query,
			weights=self.weights,
			length_normalization_words=QUERY_LENGTH_NORMALIZATION_WORDS,
		)
		selected_top_k = self.select_top_k(complexity_score)
		query_embedding = self.embedding_generator.encode_query(query)
		results = self.vector_store.search(query_embedding, top_k=selected_top_k)
		return AdaptiveRetrievalResult(
			query_features=features,
			complexity_score=complexity_score,
			complexity_level=self.get_complexity_level(complexity_score),
			selected_top_k=selected_top_k,
			results=results,
		)
