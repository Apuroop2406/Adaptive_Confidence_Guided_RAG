"""Configurable character-based chunking for loaded RAG documents."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from .data_loader import Document


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100


@dataclass(frozen=True)
class Chunk:
	"""A retrievable text segment linked to its source document."""

	chunk_id: str
	document_id: str
	text: str
	metadata: Dict[str, Any] = field(default_factory=dict)


def _validate_chunk_parameters(chunk_size: int, chunk_overlap: int) -> None:
	if chunk_size <= 0:
		raise ValueError("chunk_size must be greater than zero.")
	if chunk_overlap < 0:
		raise ValueError("chunk_overlap cannot be negative.")
	if chunk_overlap >= chunk_size:
		raise ValueError("chunk_overlap must be smaller than chunk_size.")


def chunk_text(
	text: str,
	chunk_size: int = DEFAULT_CHUNK_SIZE,
	chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
	"""Split text into overlapping character windows for retrieval experiments."""
	_validate_chunk_parameters(chunk_size, chunk_overlap)
	if not text:
		return []

	step = chunk_size - chunk_overlap
	return [text[start : start + chunk_size] for start in range(0, len(text), step)]


def chunk_documents(
	documents: Sequence[Document],
	chunk_size: int = DEFAULT_CHUNK_SIZE,
	chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Chunk]:
	"""Chunk documents while preserving provenance for later evaluation."""
	_validate_chunk_parameters(chunk_size, chunk_overlap)
	chunks: List[Chunk] = []

	for document in documents:
		for chunk_index, text in enumerate(
			chunk_text(document.text, chunk_size, chunk_overlap)
		):
			start = chunk_index * (chunk_size - chunk_overlap)
			metadata = dict(document.metadata)
			metadata.update(
				{
					"chunk_index": chunk_index,
					"start": start,
					"end": min(start + chunk_size, len(document.text)),
				}
			)
			chunks.append(
				Chunk(
					chunk_id=f"{document.document_id}:chunk:{chunk_index}",
					document_id=document.document_id,
					text=text,
					metadata=metadata,
				)
			)

	return chunks
