from pdf_rag_chatbot.retrieval.semantic_search import retrieve_chunks
from pdf_rag_chatbot.retrieval.keyword_search import keyword_search


def reciprocal_rank_fusion(
    semantic_results: list[tuple[str, str, float]],
    keyword_results: list[tuple[str, str, float]],
    k: int=60
) -> list[tuple[str, str, float]]:
    
    scores = {}
    documents = {}
    
    rankings = [semantic_results, keyword_results]
    
    for ranking in rankings:
        for rank, (chunk_id, document, _) in enumerate(ranking, start=1):
            
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 /(k + rank)
            
            documents[chunk_id] = document
            
    ranked_ids  = sorted(
        scores,
        key = scores.get,
        reverse=True
    )
            
    
    return [
         (chunk_id, documents[chunk_id], scores[chunk_id])
        for chunk_id in ranked_ids
        ]
    
    
def hybrid_search(question: str, top_k: int=3):
    
    semantic_results = retrieve_chunks(question, top_k)
    keyword_results = keyword_search(question, top_k)
    
    combined_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )
    
    return combined_results[:top_k]
            