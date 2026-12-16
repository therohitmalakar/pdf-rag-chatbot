from pdf_rag_chatbot.retrieval.semantic_search import retrieve_chunks
from pdf_rag_chatbot.retrieval.keyword_search import keyword_search


def reciprocal_rank_fusion(
    semantic_results: list[str],
    keyword_results: list[str],
    k: int=60
) -> list[tuple[str, float]]:
    
    scores = {}
    
    rankings = [semantic_results, keyword_results]
    
    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):
            
            if document not in scores:
                scores[document] = 0
                
            scores[document] += 1 / (k + rank)
            
    ranked_documents = sorted(
        scores.items(),
        key= lambda item: item[1],
        reverse= True
    )
    
    return ranked_documents
    
    
def hybrid_search(question: str, top_k: int=3) -> list[tuple[str, float]]:
    
    semantic_results = retrieve_chunks(question, top_k)
    keyword_results = keyword_search(question, top_k)
    
    combined_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results
    )
    
    return combined_results[:top_k]
            