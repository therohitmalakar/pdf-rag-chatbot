
from pdf_rag_chatbot.retrieval.hybrid_search import (
    hybrid_search,
    reciprocal_rank_fusion
)

semantic_results = [
    "Document A",
    "Document B",
    "Document C"
]

keyword_results = [
    "Document B",
    "Document C",
    "Document A"
]

# Test RRF independently
rrf_results = reciprocal_rank_fusion(
    semantic_results,
    keyword_results
)

print("\nRRF Ranking:")

for document, score in rrf_results:
    print(f"Document: {document}")
    print(f"Score: {score:.6f}")
    print("-" * 50)


# Test actual hybrid search
question = "What is Rohit's email address?"

hybrid_results = hybrid_search(question)

print("\nHybrid Search Results:")

for document, score in hybrid_results:
    print(f"\nDocument: {document}")
    print(f"\nRRF Score: {score:.6f}")
    print("-" * 50)
