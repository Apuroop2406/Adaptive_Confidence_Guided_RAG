# Adaptive Confidence-Guided Retrieval-Augmented Generation

Research-oriented RAG baseline and ablation framework.

## Run Modes

Interactive user mode loads the index and LLM once, then accepts repeated
questions:

```powershell
.\venv\Scripts\python.exe main.py
.\venv\Scripts\python.exe main.py --debug
```

Research mode is separate and processes the configured RAGBench subset:

```powershell
.\venv\Scripts\python.exe experiments\run_experiment.py
```


Interactive mode prints a concise query analysis, adaptive retrieval result,
multi-factor confidence decision, final evidence count, grounded answer, and
timings. Debug mode additionally prints feature values and retrieval scores.
The research command writes fresh per-mode CSVs, `results/results.csv`,
`results/summary.json`, and plots under `results/plots/`.

Implementation is being developed incrementally according to the project steps.

## Current Step

**Step 16** adds evaluation metrics, an ablation runner that executes all three experiment modes with a shared index, and research visualization. The existing root `baseline_rag.py` remains the untouched prototype.

### Step 16: Evaluation, Ablation, and Visualization

Compare experiment results across all three modes (baseline, adaptive, adaptive+confidence) with unified metrics and plots.

**Evaluation Metrics** (`src/evaluation.py`):
- Load experiment CSVs and compute per-mode statistics
- Mean and standard deviation for retrieval, generation, and total latency
- Document count and efficiency metrics
- Cross-mode comparison framework

```python
from src.evaluation import compare_experiment_modes
from pathlib import Path

metrics = compare_experiment_modes(
    baseline_path=Path("results/baseline_results.csv"),
    adaptive_path=Path("results/adaptive_results.csv"),
    confidence_path=Path("results/confidence_results.csv"),
)
for mode, m in metrics.items():
    print(f"{mode}: {m.total_time_mean:.3f}s, {m.document_count_mean:.1f} docs")
```

**Ablation Runner** (`experiments/run_ablation.py`):
- Build a single shared vector store and embedding model
- Execute baseline, adaptive, and confidence-guided retrievers in sequence
- Log all results to their respective CSVs
- Compute metrics and generate comparison plots

```powershell
.\venv\Scripts\python.exe -m experiments.run_ablation
```

Runs all three modes against the same query with shared index for fair latency comparison.

**Research Plots** (`src/plotting.py`):
- Retrieval latency comparison (baseline vs adaptive vs confidence)
- Generation latency comparison
- Total latency comparison
- Average document count by mode

Plots are saved to `results/plots/` with:
```python
from src.plotting import create_research_plots

create_research_plots(metrics, output_dir=Path("results/plots"))
```

The local debug corpus loads by default:

```python
from src.data_loader import load_documents

documents = load_documents()
```

Documents can be chunked with the research defaults of `chunk_size=500` and
`chunk_overlap=100`:

```python
from src.chunking import chunk_documents

chunks = chunk_documents(documents)
```

Each chunk retains its source document ID and character offsets for later
retrieval and evaluation.

Embeddings use `sentence-transformers/all-MiniLM-L6-v2` by default:

```python
from src.embeddings import EmbeddingGenerator

embedder = EmbeddingGenerator()
vectors = embedder.encode([chunk.text for chunk in chunks])
```

The returned NumPy array is `float32` and can be passed directly to FAISS in
the vector store. The model is loaded lazily when an
`EmbeddingGenerator` is created.

Create and search the store:

```python
from src.vector_store import FaissVectorStore

store = FaissVectorStore(embedder.embedding_dimension)
store.add(chunks, vectors)
results = store.search(embedder.encode_query("What is RAG?"), top_k=5)
```

Each result contains the original `Chunk` and its FAISS squared L2 distance
in `result.chunk` and `result.score`.

Baseline retrieval uses `BASELINE_TOP_K = 5` from `config.py`:

```python
from src.baseline_rag import BaselineRetriever

retriever = BaselineRetriever(embedder, store)
results = retriever.retrieve("What is RAG?")
```

The baseline always performs one FAISS retrieval using the configured fixed K.

Generation uses `LLM_MODEL_NAME` from `config.py`, defaulting to
`TinyLlama/TinyLlama-1.1B-Chat-v1.0`:

```python
from src.generator import HuggingFaceGenerator

generator = HuggingFaceGenerator()
answer = generator.generate("What is RAG?", results)
```

The prompt requires answers to use only retrieved context and to report when
sufficient information is unavailable. Model loading is lazy and requires the
model weights to be available locally or downloadable from Hugging Face.

Run the baseline experiment from the project root:

```powershell
.\venv\Scripts\python.exe -m experiments.run_baseline
```

The runner loads the local corpus, chunks and embeds it, builds a FAISS index,
retrieves the fixed five documents, generates one answer, and appends a record
to `results/baseline_results.csv`.

Analyze a query with five normalized signals:

```python
from src.query_analyzer import analyze_query

features = analyze_query("Why is RAG different from standard retrieval?")
print(features.as_dict())
```

The signals cover query length, reasoning, comparison, entities, and
multi-part structure. Calculate the initial weighted score with:

```python
from src.query_analyzer import analyze_query_complexity

features, complexity_score = analyze_query_complexity("Why is RAG different?")
```

Initial weights are stored in `config.py` and are experimental parameters,
not claims of optimal values. Adaptive retrieval uses this score in Step 11.

Adaptive retrieval selects `K=3`, `K=5`, or `K=8` using configurable thresholds:

```python
from src.adaptive_retriever import AdaptiveRetriever

adaptive = AdaptiveRetriever(embedder, store)
retrieval = adaptive.retrieve("Why is RAG different from standard retrieval?")
print(retrieval.complexity_score, retrieval.selected_top_k)
```

The result includes the extracted features, complexity score, selected depth,
and ranked FAISS results. Initial thresholds and depths are experimental
parameters in `config.py`.

Confidence-guided retrieval expands the adaptive result when its score is below
`CONFIDENCE_THRESHOLD`:

```python
from src.confidence_scorer import ConfidenceGuidedRetriever

confidence_retriever = ConfidenceGuidedRetriever(embedder, store)
retrieval = confidence_retriever.retrieve("What is RAG?")
print(
	retrieval.initial_confidence,
	retrieval.final_confidence,
	retrieval.additional_retrieval,
	retrieval.retrieval_rounds,
)
```

`MAX_RETRIEVAL_ROUNDS` prevents unbounded retrieval. Additional results are
deduplicated by chunk ID before the final confidence score is calculated.

Run the confidence-aware experiment from the project root:

```powershell
.\venv\Scripts\python.exe -m experiments.run_confidence
```

It writes records to `results/confidence_results.csv` while preserving the
separate baseline and adaptive result files.

Run the adaptive experiment from the project root:

```powershell
.\venv\Scripts\python.exe -m experiments.run_adaptive
```

It writes adaptive records to `results/adaptive_results.csv`, leaving the
baseline records in `results/baseline_results.csv` for direct comparison.

Run the complete clean five-query ablation:

```powershell
.\venv\Scripts\python.exe -m experiments.run_ablation
```

Each run clears old result files, prints the query features, complexity level,
selected top-k, actual FAISS count, confidence factors, decision, final
evidence count, answer, and timings. It generates comparison plots under
`results/plots/`.

The local corpus has no ground-truth relevance labels or reference answers,
so accuracy, Precision@K, Recall@K, and faithfulness are reported as
`Not available for current dataset` rather than estimated.

Score retrieved evidence with four normalized signals:

```python
from src.confidence_scorer import score_retrieval_confidence

confidence = score_retrieval_confidence("What is RAG?", results)
print(confidence.confidence_score, confidence.components.as_dict())
```

The score combines semantic similarity, evidence coverage, retrieval-score
consistency, and document diversity. Initial weights are experimental
parameters in `config.py` and are not claims of optimal values. Additional
retrieval based on this score is implemented in Step 14.

Hugging Face datasets can be selected without changing pipeline code:

```python
documents = load_documents(
	source="huggingface",
	dataset_name="your-dataset",
	split="train",
	text_column="text",
)
```

RAGBench is supported through its named subset configurations. The default
research configuration is `rungalileo/ragbench`, subset `hotpotqa`, split
`test`, with a development limit in `config.py`:

```python
from src.data_loader import load_ragbench_examples

examples = load_ragbench_examples(subset="hotpotqa", split="test", limit=100)
example = examples[0]
print(example.question, example.answer, len(example.documents))
```

For retrieval-only construction, `load_documents(source="ragbench", ...)`
flattens the passages while preserving each example's question and reference
answer in metadata. RAGBench's reference response and support annotations are
available for later evaluation; they are not used to alter retrieval.
