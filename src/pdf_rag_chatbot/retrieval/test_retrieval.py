from pdf_rag_chatbot.retrieval.semantic_search import retrieve_chunks
from pdf_rag_chatbot.retrieval.keyword_search import keyword_search

question = "What is Rohit's email address?"

print("\nSEMANTIC SEARCH")
for chunk_id, document, score in retrieve_chunks(question):
    print("ID:", chunk_id)
    print("Score:", score)
    print("Document:", document[:150])
    print("-" * 40)

print("\nKEYWORD SEARCH")
for chunk_id, document, score in keyword_search(question):
    print("ID:", chunk_id)
    print("Score:", score)
    print("Document:", document[:150])
    print("-" * 40)