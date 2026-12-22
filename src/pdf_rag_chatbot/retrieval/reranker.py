from sentence_transformers import CrossEncoder


reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank_chunks(
    question: str,
    retrieved_chunks: list[tuple[str, float]],
    top_k: int=3
) -> list[tuple[str, float]]:
    
    if not retrieved_chunks:
        return []
    
    
    documents = [
        document for document, rrf_score in retrieved_chunks
    ]
    
    pairs = [
        (question, document)
        for document in documents
    ]
    
    
    relevance_score = reranker_model.predict(pairs)
    
    ranked_documents = list(zip(documents, relevance_score))
    
    ranked_documents.sort(
        key=lambda item: item[1],
        reverse=True
    )
    
    return ranked_documents[:top_k]