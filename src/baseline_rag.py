"""Fixed-depth baseline retrieval for fair RAG comparisons."""

from typing import List

from config import BASELINE_TOP_K

from .embeddings import EmbeddingGenerator
from .vector_store import FaissVectorStore, SearchResult


class BaselineRetriever:
	"""Retrieve a fixed number of nearest chunks for every query."""

	def __init__(
		self,
		embedding_generator: EmbeddingGenerator,
		vector_store: FaissVectorStore,
		top_k: int = BASELINE_TOP_K,
	) -> None:
		if top_k <= 0:
			raise ValueError("top_k must be greater than zero.")
		self.embedding_generator = embedding_generator
		self.vector_store = vector_store
		self.top_k = top_k

	def retrieve(self, query: str) -> List[SearchResult]:
		"""Encode a query and perform one fixed-K FAISS retrieval."""
		if not query.strip():
			raise ValueError("query must not be empty.")
		query_embedding = self.embedding_generator.encode_query(query)
		return self.vector_store.search(query_embedding, top_k=self.top_k)
