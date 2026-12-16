import re
from rank_bm25 import BM25Okapi

from pdf_rag_chatbot.vector_store import collection


def tokenize(text: str) -> list[str]:
    pattern = r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|[a-z0-9]+"
    
    return re.findall(pattern, text.lower())


def keyword_search(question: str, top_k: int=3) -> list[str]:
    
    results = collection.get(
        where= {"source": "rohit.pdf"},
        include= ["documents"]
    )
    
    documents = results["documents"]
    
    if not documents:
        return []
    
    tokenized_documents = [
       tokenize(document)
        for document in documents
    ]
    
    bm25 = BM25Okapi(tokenized_documents)
    
    tokenized_query = tokenize(question)
    
    scores = bm25.get_scores(tokenized_query)
    
    print("\nTokenized query:", tokenized_query)
    print("\nBM25 scores:", scores)
    print("\nDocuments:", documents)
    
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )
    
    return [
        documents[index]
        for index in ranked_indices[:top_k]
        if scores[index] > 0
    ]
    
    
if __name__ == "__main__":
    
    test_queries = [
    "Rohit",
    "rohitmalakar437@gmail.com",
    "What is Rohit's email address?"
   ]

    for query in test_queries:
       retrieved = keyword_search(query, top_k=3)

       print("\nQuery:", query)
       print("Retrieved:", retrieved)
    
    # question = "What is Rohit's email address?"
    
    # retrieved_chunks = keyword_search(question, top_k=3)
    
    # print("\nQuestion:", question)
    
    # print("\nBM25 Retrieved Chunks:")
    
    # for index, chunk in enumerate(retrieved_chunks, start=1):
    #     print(f"\nChunk {index}:")
    #     print(chunk)