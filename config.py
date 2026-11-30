"""Central experiment configuration for reproducible RAG experiments."""


BASELINE_TOP_K = 5
MIN_TOP_K = 3
MAX_TOP_K = 8
QUERY_LENGTH_NORMALIZATION_WORDS = 20

# Initial experimental parameters; they are not claimed to be optimal.
QUERY_COMPLEXITY_WEIGHTS = {
	"query_length": 0.2,
	"reasoning": 0.2,
	"comparison": 0.2,
	"entity": 0.2,
	"multi_part": 0.2,
}
COMPLEXITY_THRESHOLD_1 = 0.30
COMPLEXITY_THRESHOLD_2 = 0.60
COMPLEXITY_THRESHOLD_3 = 0.80
ADAPTIVE_TOP_K_LOW = 3
ADAPTIVE_TOP_K_MEDIUM = 5
ADAPTIVE_TOP_K_HIGH = 7
ADAPTIVE_TOP_K_VERY_HIGH = 10

# Initial experimental parameters; they are not claimed to be optimal.
CONFIDENCE_WEIGHTS = {
	"similarity": 0.35,
	"coverage": 0.30,
	"consistency": 0.20,
	"diversity": 0.15,
}
CONFIDENCE_THRESHOLD = 0.60
INSUFFICIENT_EVIDENCE_MESSAGE = "Insufficient evidence in the retrieved documents to answer this question."
SEMANTIC_SIMILARITY_WEIGHT = 0.35
EVIDENCE_COVERAGE_WEIGHT = 0.30
CONSISTENCY_WEIGHT = 0.20
DIVERSITY_WEIGHT = 0.15
MAX_RETRIEVAL_ROUNDS = 2
ADDITIONAL_RETRIEVAL_FACTOR = 2

GENERATION_MODEL = "sshleifer/tiny-gpt2"
LLM_MODEL_NAME = GENERATION_MODEL
LLM_MAX_NEW_TOKENS = 32
LLM_MAX_INPUT_TOKENS = 512
INTERACTIVE_CONTEXT_CHARS = 3000
INTERACTIVE_USE_LOCAL_DATA = True
RAGBENCH_SUBSET = "hotpotqa"
RAGBENCH_SPLIT = "test"
RAGBENCH_LIMIT = 100
DATASET_SOURCE = "ragbench"
LLM_TEMPERATURE = 0.0
