"""Grounded causal-language-model generation for the RAG pipelines."""

import re
from typing import Any, List, Optional, Sequence, Union

from .vector_store import SearchResult


DEFAULT_LLM_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_INPUT_TOKENS = 512
DEFAULT_CONTEXT_CHARS = 3000


def build_prompt(query: str, context: str) -> str:
	"""Build the baseline instruction that constrains answers to retrieved evidence."""
	if not query.strip():
		raise ValueError("query must not be empty.")
	return (
		"You are an evidence-grounded question answering system.\n"
		"Answer the user's question ONLY using the provided retrieved context.\n"
		"If the context does not contain enough information to answer the question, "
		"say: 'Insufficient evidence in the retrieved documents to answer this question.'\n"
		"Do not use outside knowledge. Do not guess. Do not invent facts.\n"
		"Give a concise answer.\n\n"
		f"Question:\n{query.strip()}\n\n"
		f"Retrieved Context:\n{context.strip()}\n\n"
		"Answer:"
	)


def context_from_results(results: Sequence[SearchResult]) -> str:
	"""Combine retrieved chunk text in ranked order for the generation prompt."""
	return "\n\n".join(result.chunk.text for result in results)


class HuggingFaceGenerator:
	"""Lazy-load and run a configurable Hugging Face causal language model."""

	def __init__(
		self,
		model_name: str = DEFAULT_LLM_MODEL,
		max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
		temperature: float = DEFAULT_TEMPERATURE,
		max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
		max_context_chars: int = DEFAULT_CONTEXT_CHARS,
		model: Optional[Any] = None,
		tokenizer: Optional[Any] = None,
	) -> None:
		if max_new_tokens <= 0:
			raise ValueError("max_new_tokens must be greater than zero.")
		if temperature < 0:
			raise ValueError("temperature cannot be negative.")
		if max_input_tokens <= 0:
			raise ValueError("max_input_tokens must be greater than zero.")
		if max_context_chars <= 0:
			raise ValueError("max_context_chars must be greater than zero.")
		self.model_name = model_name
		self.max_new_tokens = max_new_tokens
		self.temperature = temperature
		self.max_input_tokens = max_input_tokens
		self.max_context_chars = max_context_chars

		if model is None or tokenizer is None:
			from transformers import AutoModelForCausalLM, AutoTokenizer

			self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
			self.model = model or AutoModelForCausalLM.from_pretrained(model_name)
		else:
			self.model = model
			self.tokenizer = tokenizer
		if hasattr(self.model, "eval"):
			self.model.eval()
		if getattr(self.tokenizer, "pad_token_id", None) is None:
			self.tokenizer.pad_token = self.tokenizer.eos_token

	def generate(self, query: str, context: Union[str, Sequence[SearchResult]]) -> str:
		"""Generate an answer from raw context or ranked retrieval results."""
		results = context if not isinstance(context, str) else None
		if not isinstance(context, str):
			context = context_from_results(context)
		context = context[: self.max_context_chars]
		prompt = build_prompt(query, context)
		inputs = self.tokenizer(
			prompt,
			return_tensors="pt",
			truncation=True,
			max_length=self.max_input_tokens,
		)
		device = getattr(self.model, "device", None)
		if device is not None and hasattr(inputs, "items"):
			inputs = {
				key: value.to(device) if hasattr(value, "to") else value
				for key, value in inputs.items()
			}

		generation_kwargs = {
			"max_new_tokens": self.max_new_tokens,
			"do_sample": self.temperature > 0,
			"pad_token_id": self.tokenizer.pad_token_id,
		}
		if self.temperature > 0:
			generation_kwargs["temperature"] = self.temperature
		try:
			import torch

			with torch.inference_mode():
				output = self.model.generate(**inputs, **generation_kwargs)
		except ImportError:
			output = self.model.generate(**inputs, **generation_kwargs)
		input_length = inputs["input_ids"].shape[-1]
		generated_tokens = output[0][input_length:]
		answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
		if self._is_unusable(answer):
			return self._grounded_fallback(context, results)
		return answer

	@staticmethod
	def _is_unusable(answer: str) -> bool:
		"""Reject empty or degenerate repetition from very small local models."""
		tokens = re.findall(r"[A-Za-z0-9']+", answer.lower())
		if not tokens:
			return True
		return len(tokens) >= 8 and len(set(tokens)) / len(tokens) < 0.35

	@staticmethod
	def _grounded_fallback(
		context: str, results: Optional[Sequence[SearchResult]]
	) -> str:
		"""Use final retrieved evidence when the tiny model emits repetition."""
		text = results[0].chunk.text.strip() if results else context.strip()
		first_sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
		return first_sentence or "Insufficient evidence in the retrieved documents to answer this question."

