from sentence_transformers import CrossEncoder


reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank_chunks(
    question: str,
    retrieved_chunks: list[tuple[str, str, float]],
    top_k: int=3
) -> list[tuple[str, str, float]]:
    
    if not retrieved_chunks:
        return []
    
    
    pairs = [
        (question, document)
        for chunk_id, document, rrf_score in retrieved_chunks
    ]
    
    
    relevance_score = reranker_model.predict(pairs)
    
    ranked_chunks =[ 
        (chunk_id, document, float(score))  
        for (chunk_id, document, _), score
        in zip(retrieved_chunks, relevance_score)]
    
    ranked_chunks.sort(
        key=lambda item: item[2],
        reverse=True
    )
    
    return ranked_chunks[:top_k]