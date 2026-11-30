from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


# ==========================================
# 1. LOAD DOCUMENT
# ==========================================

with open("data/knowledge.txt", "r", encoding="utf-8") as file:
    text = file.read()

print("Document loaded.")
print("Characters:", len(text))


# ==========================================
# 2. CHUNK DOCUMENT
# ==========================================

def create_chunks(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


chunks = create_chunks(text)

print("Number of chunks:", len(chunks))


# ==========================================
# 3. LOAD EMBEDDING MODEL
# ==========================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")


# ==========================================
# 4. CREATE EMBEDDINGS
# ==========================================

embeddings = embedding_model.encode(
    chunks,
    convert_to_numpy=True
)

print("Embeddings created.")
print("Embedding shape:", embeddings.shape)


# ==========================================
# 5. CREATE FAISS INDEX
# ==========================================

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(
    embeddings.astype("float32")
)

print("FAISS index created.")
print("Number of vectors:", index.ntotal)


# ==========================================
# 6. RETRIEVAL FUNCTION
# ==========================================

def retrieve(query, k=3):

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    )

    distances, indices = index.search(
        query_embedding.astype("float32"),
        k
    )

    results = []

    for i, distance in zip(indices[0], distances[0]):

        results.append({
            "text": chunks[i],
            "distance": float(distance)
        })

    return results


# ==========================================
# 7. TEST QUERY
# ==========================================

query = "What is Retrieval-Augmented Generation?"

results = retrieve(
    query,
    k=3
)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 60)
print("QUERY")
print("=" * 60)

print(query)

print("\n" + "=" * 60)
print("RETRIEVED DOCUMENTS")
print("=" * 60)

for i, result in enumerate(results, 1):

    print(f"\n--- Document {i} ---")

    print("Distance:",
          result["distance"])

    print(result["text"])