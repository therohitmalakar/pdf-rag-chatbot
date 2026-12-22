
from pdf_rag_chatbot.retrieval.hybrid_search import hybrid_search

question = "What is Rohit's email address?"

results = hybrid_search(question)

for chunk_id, document, score in results:
    print("ID:", chunk_id)
    print("RRF Score:", score)
    print("Document:", document[:150])
    print("-" * 40)
