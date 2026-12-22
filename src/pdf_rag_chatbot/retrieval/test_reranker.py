from pdf_rag_chatbot.retrieval.hybrid_search import hybrid_search
from pdf_rag_chatbot.retrieval.reranker import rerank_chunks

question = "What is Rohit's email address?"

hybrid_results = hybrid_search(question, top_k=10)

print("\nBEFORE RERANKING")
for chunk_id, document, score in hybrid_results:
    print("ID:", chunk_id)
    print("RRF Score:", score)

reranked_results = rerank_chunks(
    question,
    hybrid_results,
    top_k=3
)

print("\nAFTER RERANKING")
for chunk_id, document, score in reranked_results:
    print("ID:", chunk_id)
    print("CrossEncoder Score:", score)
    print("Document:", document[:150])
    print("-" * 40)