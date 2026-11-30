"""FAISS-backed vector storage and similarity search for RAG chunks."""

from pathlib import Path
from typing import List, Sequence

import faiss
import numpy as np

from .chunking import Chunk


class SearchResult:
	"""A chunk returned by FAISS together with a distance score."""

	def __init__(self, chunk: Chunk, score: float) -> None:
		self.chunk = chunk
		self.score = score


class FaissVectorStore:
	"""Manage a flat FAISS index and the chunk metadata beside it."""

	def __init__(self, dimension: int) -> None:
		if dimension <= 0:
			raise ValueError("dimension must be greater than zero.")
		self.dimension = dimension
		self.index = faiss.IndexFlatL2(dimension)
		self.chunks: List[Chunk] = []

	def add(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
		"""Add chunk vectors while keeping FAISS row order aligned with chunks."""
		vectors = self._prepare_vectors(embeddings)
		if len(chunks) != vectors.shape[0]:
			raise ValueError("The number of chunks must match the embedding rows.")
		if not chunks:
			return

		self.index.add(vectors)
		self.chunks.extend(chunks)

	def search(self, query_embedding: np.ndarray, top_k: int) -> List[SearchResult]:
		"""Return nearest chunks with squared L2 distances in FAISS order."""
		if top_k <= 0:
			raise ValueError("top_k must be greater than zero.")
		if self.index.ntotal == 0:
			return []

		query = self._prepare_vectors(query_embedding)
		if query.shape[0] != 1:
			raise ValueError("query_embedding must contain exactly one vector.")

		actual_top_k = min(top_k, self.index.ntotal)
		distances, indices = self.index.search(query, actual_top_k)
		return [
			SearchResult(self.chunks[index], float(distance))
			for index, distance in zip(indices[0], distances[0])
			if index >= 0
		]

	def save(self, index_path: Path) -> None:
		"""Persist the FAISS index; chunk metadata remains in memory for now."""
		faiss.write_index(self.index, str(index_path))

	def _prepare_vectors(self, vectors: np.ndarray) -> np.ndarray:
		prepared = np.asarray(vectors, dtype=np.float32)
		if prepared.ndim == 1:
			prepared = prepared.reshape(1, -1)
		if prepared.ndim != 2 or prepared.shape[1] != self.dimension:
			raise ValueError(
				f"Expected vectors with shape (n, {self.dimension}), "
				f"received {prepared.shape}."
			)
		return np.ascontiguousarray(prepared)
