from pdf_rag_chatbot.embeddings import model
from pdf_rag_chatbot.vector_store import collection


# This function retrieves relevant PDF chunks from ChromaDB.
def retrieve_chunks(question: str, top_k: int = 3) -> list[tuple[str, str, float]]:
    
    total_records = collection.count()
    
    if total_records == 0:
        return []
    
    query_embedding = model.encode(question).tolist()
    
    results = collection.query(
        query_embeddings= [query_embedding],
        n_results= top_k,
        where={"source": "rohit.pdf"}
    )
    
    if not results["documents"] or not results["documents"][0]:
        return []
    
    retrieved_ids = results["ids"][0]
    retrieved_documents = results["documents"][0]
    retrieved_distances = results["distances"][0]
    
    distance_threshold = 1.6
    
    filtered_results = []
    
    
    for chunk_id, document, distance in zip(
        retrieved_ids,
        retrieved_documents,
        retrieved_distances
    ):
        if distance <= distance_threshold:
            filtered_results.append((chunk_id, document, distance))
            
    return filtered_results
