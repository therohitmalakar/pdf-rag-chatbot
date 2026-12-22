from pdf_rag_chatbot.retrieval.hybrid_search import hybrid_search
from pdf_rag_chatbot.retrieval.reranker import rerank_chunks


question = "Which database has Rohit used in his backend projects?"


retrieved_chunks = hybrid_search(question, top_k=10)


reranked_chunks = rerank_chunks(
    question,
    retrieved_chunks,
    top_k=3
)


for document, score in reranked_chunks:
    print("Relevance Score:", score)
    print("Document:", document)
    print("-" * 50)