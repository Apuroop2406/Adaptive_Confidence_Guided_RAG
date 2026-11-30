"""Lightweight query feature extraction for adaptive retrieval experiments."""

import re
from dataclasses import asdict, dataclass
from typing import Dict, Mapping

from config import QUERY_COMPLEXITY_WEIGHTS, QUERY_LENGTH_NORMALIZATION_WORDS

REASONING_TERMS = {
	"why",
	"how",
	"explain",
	"reason",
	"cause",
	"effect",
	"impact",
	"because",
	"therefore",
	"derive",
}
COMPARISON_TERMS = {
	"compare",
	"comparison",
	"versus",
	"vs",
	"difference",
	"different",
	"similar",
	"better",
	"worst",
	"advantages",
	"disadvantages",
}
MULTI_PART_TERMS = {"and", "also", "then", "additionally", "alongside"}


@dataclass(frozen=True)
class QueryFeatures:
	"""Normalized query signals used by the Step 10 complexity score."""

	query_length: int
	query_length_score: float
	reasoning_score: float
	comparison_score: float
	entity_score: float
	multi_part_score: float

	def as_dict(self) -> Dict[str, float]:
		"""Return feature names and values for experiment logging."""
		return asdict(self)


def calculate_complexity_score(
	features: QueryFeatures,
	weights: Mapping[str, float] = QUERY_COMPLEXITY_WEIGHTS,
) -> float:
	"""Calculate a weighted normalized score without asserting weight optimality."""
	feature_values = {
		"query_length": features.query_length_score,
		"reasoning": features.reasoning_score,
		"comparison": features.comparison_score,
		"entity": features.entity_score,
		"multi_part": features.multi_part_score,
	}
	if set(weights) != set(feature_values):
		raise ValueError("weights must contain exactly the five query feature names.")
	if any(weight < 0 for weight in weights.values()):
		raise ValueError("complexity weights cannot be negative.")
	weight_total = sum(weights.values())
	if weight_total <= 0:
		raise ValueError("at least one complexity weight must be greater than zero.")

	weighted_score = sum(
		weights[name] * feature_values[name] for name in feature_values
	)
	return _bounded_score(weighted_score / weight_total)


def _bounded_score(value: float) -> float:
	return max(0.0, min(1.0, value))


def _keyword_score(tokens: set[str], keywords: set[str]) -> float:
	return _bounded_score(len(tokens.intersection(keywords)) / 2.0)


def _entity_score(tokens: list[str]) -> float:
	"""Estimate entity density from proper-case, acronym, and numeric tokens."""
	entity_tokens = [
		token
		for token in tokens
		if re.search(r"[A-Z].*[A-Z]|\d", token)
		or (token[:1].isupper() and token[1:].islower())
	]
	return _bounded_score(len(entity_tokens) / 3.0)


def analyze_query(
	query: str,
	length_normalization_words: int = QUERY_LENGTH_NORMALIZATION_WORDS,
) -> QueryFeatures:
	"""Extract multiple bounded signals without using query length alone."""
	if not query.strip():
		raise ValueError("query must not be empty.")
	if length_normalization_words <= 0:
		raise ValueError("length_normalization_words must be greater than zero.")

	tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", query)
	lower_tokens = {token.lower() for token in tokens}
	word_count = len(tokens)
	question_parts = len(re.findall(r"[?;]", query))
	multi_part_markers = len(lower_tokens.intersection(MULTI_PART_TERMS))

	return QueryFeatures(
		query_length=word_count,
		query_length_score=_bounded_score(word_count / length_normalization_words),
		reasoning_score=_keyword_score(lower_tokens, REASONING_TERMS),
		comparison_score=_bounded_score(
			(_keyword_score(lower_tokens, COMPARISON_TERMS) * 0.7)
			+ (0.3 if re.search(r"\b(vs|versus)\b|\bbetween\b", query, re.I) else 0.0)
		),
		entity_score=_entity_score(tokens),
		multi_part_score=_bounded_score(
			(multi_part_markers / 2.0) + (question_parts / 2.0)
		),
	)


def analyze_query_complexity(
	query: str,
	weights: Mapping[str, float] = QUERY_COMPLEXITY_WEIGHTS,
	length_normalization_words: int = QUERY_LENGTH_NORMALIZATION_WORDS,
) -> tuple[QueryFeatures, float]:
	"""Extract query features and calculate their configurable aggregate score."""
	features = analyze_query(query, length_normalization_words)
	return features, calculate_complexity_score(features, weights)
