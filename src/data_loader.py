"""Load local documents or Hugging Face datasets for the RAG pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_PATH = PROJECT_ROOT / "data" / "data" / "knowledge.txt"


@dataclass(frozen=True)
class Document:
	"""A source document with stable identity and extensible metadata."""

	document_id: str
	text: str
	metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RagBenchExample:
	"""One RAGBench question, its reference response, and source passages."""

	example_id: str
	question: str
	answer: str
	documents: List[Document]
	metadata: Dict[str, Any] = field(default_factory=dict)


def load_local_documents(path: Path = DEFAULT_LOCAL_PATH) -> List[Document]:
	"""Load the debug corpus while preserving its source path for experiments."""
	source_path = Path(path)
	if not source_path.is_file():
		raise FileNotFoundError(f"Local dataset file not found: {source_path}")

	text = source_path.read_text(encoding="utf-8").strip()
	if not text:
		raise ValueError(f"Local dataset file is empty: {source_path}")

	return [
		Document(
			document_id=source_path.stem,
			text=text,
			metadata={"source": str(source_path)},
		)
	]


def load_huggingface_documents(
	dataset_name: str,
	dataset_config: Optional[str] = None,
	split: str = "train",
	text_column: str = "text",
	limit: Optional[int] = None,
) -> List[Document]:
	"""Load text records from Hugging Face without requiring it for local runs."""
	try:
		from datasets import load_dataset
	except ImportError as error:
		raise ImportError(
			"Hugging Face loading requires the optional 'datasets' package."
		) from error

	dataset = load_dataset(dataset_name, name=dataset_config, split=split)
	documents: List[Document] = []
	record_limit = len(dataset) if limit is None else min(limit, len(dataset))

	for index in range(record_limit):
		record = dataset[index]
		if text_column not in record:
			raise KeyError(
				f"Text column '{text_column}' is missing from dataset record."
			)

		text = str(record[text_column]).strip()
		if not text:
			continue

		metadata = {
			key: value for key, value in record.items() if key != text_column
		}
		metadata.update(
			{
				"dataset": dataset_name,
				"split": split,
				"source_index": index,
			}
		)
		documents.append(
			Document(
				document_id=f"{dataset_name}:{split}:{index}",
				text=text,
				metadata=metadata,
			)
		)

	if not documents:
		raise ValueError("The selected dataset split contains no non-empty text.")
	return documents


def load_ragbench_examples(
	subset: str = "hotpotqa",
	split: str = "test",
	limit: Optional[int] = None,
) -> List[RagBenchExample]:
	"""Load RAGBench examples and preserve passage-level provenance."""
	try:
		from datasets import load_dataset
	except ImportError as error:
		raise ImportError(
			"RAGBench loading requires the 'datasets' package."
		) from error

	dataset = load_dataset("rungalileo/ragbench", name=subset, split=split)
	record_limit = len(dataset) if limit is None else min(limit, len(dataset))
	examples: List[RagBenchExample] = []
	for index in range(record_limit):
		record = dataset[index]
		question = str(record.get("question", "")).strip()
		answer = str(record.get("response", "")).strip()
		passages = record.get("documents", []) or []
		if not question or not passages:
			continue

		example_id = str(record.get("id", f"{subset}:{split}:{index}"))
		base_metadata = {
			key: value
			for key, value in record.items()
			if key not in {"documents", "question", "response"}
		}
		base_metadata.update(
			{"dataset": "rungalileo/ragbench", "subset": subset, "split": split}
		)
		documents = [
			Document(
				document_id=f"{example_id}:document:{document_index}",
				text=str(passage).strip(),
				metadata={**base_metadata, "example_id": example_id, "question": question},
			)
			for document_index, passage in enumerate(passages)
			if str(passage).strip()
		]
		if documents:
			examples.append(
				RagBenchExample(
					example_id=example_id,
					question=question,
					answer=answer,
					documents=documents,
					metadata=base_metadata,
				)
			)

	if not examples:
		raise ValueError("The selected RAGBench split contains no usable examples.")
	return examples


def load_documents(
	source: str = "local",
	local_path: Path = DEFAULT_LOCAL_PATH,
	dataset_name: Optional[str] = None,
	dataset_config: Optional[str] = None,
	split: str = "train",
	text_column: str = "text",
	limit: Optional[int] = None,
) -> List[Document]:
	"""Select a dataset backend without hard-coding a dataset into the pipeline."""
	if source == "local":
		return load_local_documents(local_path)
	if source == "huggingface":
		if not dataset_name:
			raise ValueError("dataset_name is required for the Hugging Face source.")
		return load_huggingface_documents(
			dataset_name=dataset_name,
			dataset_config=dataset_config,
			split=split,
			text_column=text_column,
			limit=limit,
		)
	if source == "ragbench":
		examples = load_ragbench_examples(
			subset=dataset_name or "hotpotqa",
			split=split,
			limit=limit,
		)
		return [document for example in examples for document in example.documents]
	raise ValueError("source must be 'local', 'huggingface', or 'ragbench'.")
