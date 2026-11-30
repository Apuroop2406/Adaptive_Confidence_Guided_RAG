"""Sentence-transformer embeddings for documents and retrieval queries."""

from typing import List, Optional, Sequence

import numpy as np


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingGenerator:
	"""Load one embedding model and expose a consistent NumPy interface."""

	def __init__(
		self,
		model_name: str = DEFAULT_EMBEDDING_MODEL,
		normalize_embeddings: bool = False,
		model: Optional[object] = None,
	) -> None:
		self.model_name = model_name
		self.normalize_embeddings = normalize_embeddings
		if model is None:
			from sentence_transformers import SentenceTransformer

			model = SentenceTransformer(model_name)
		self.model = model

	def encode(self, texts: Sequence[str]) -> np.ndarray:
		"""Encode text into float32 vectors without changing retrieval order."""
		if not texts:
			dimension = self.embedding_dimension
			return np.empty((0, dimension), dtype=np.float32)

		embeddings = self.model.encode(
			list(texts),
			convert_to_numpy=True,
			normalize_embeddings=self.normalize_embeddings,
		)
		return np.asarray(embeddings, dtype=np.float32)

	@property
	def embedding_dimension(self) -> int:
		"""Return the vector width needed when constructing a FAISS index."""
		dimension = self.model.get_sentence_embedding_dimension()
		if dimension is None:
			raise ValueError("The embedding model did not report a vector dimension.")
		return int(dimension)

	def encode_query(self, query: str) -> np.ndarray:
		"""Encode one query and retain a two-dimensional FAISS-ready result."""
		return self.encode([query])


def embed_texts(
	texts: Sequence[str],
	model_name: str = DEFAULT_EMBEDDING_MODEL,
	normalize_embeddings: bool = False,
) -> np.ndarray:
	"""Convenience wrapper for one-shot embedding generation."""
	return EmbeddingGenerator(
		model_name=model_name,
		normalize_embeddings=normalize_embeddings,
	).encode(texts)
