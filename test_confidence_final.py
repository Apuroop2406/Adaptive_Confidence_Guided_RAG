from pathlib import Path
from src.chunking import Chunk
from src.confidence_scorer import score_retrieval_confidence
from src.vector_store import SearchResult

relevant = [SearchResult(Chunk("r", "d", "Retrieval-Augmented Generation combines retrieval with language generation."), 0.2)]
unrelated = [SearchResult(Chunk("u", "d", "Chunk size and overlap affect document processing."), 5.0)]
answerable = score_retrieval_confidence("What is Retrieval-Augmented Generation?", relevant)
unanswerable = score_retrieval_confidence("Where is Telangana?", unrelated)
Path("confidence_final_status.txt").write_text(
    f"answerable={answerable.confidence_score}\nunanswerable={unanswerable.confidence_score}\n",
    encoding="utf-8",
)
assert answerable.confidence_score > unanswerable.confidence_score
assert unanswerable.confidence_score < 0.60
