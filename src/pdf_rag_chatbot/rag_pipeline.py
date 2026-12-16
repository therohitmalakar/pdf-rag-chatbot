import chromadb
from sentence_transformers import SentenceTransformer
from pdf_rag_chatbot.claude_client import generate_answer as claude_generate_answer


#load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

#connect to chromadb

client = chromadb.PersistentClient(path="./chroma_db")


#get existing collection
collection = client.get_or_create_collection(
    name="pdf_documents"
)

# This function retrieves relevant PDF chunks from ChromaDB.
def retrieve_chunks(question: str, top_k: int = 3) -> list[str]:
    
    total_records = collection.count()
    
    print("Total records in ChromaDB:", total_records)
    
    if total_records == 0:
        return []
    
    query_embedding = model.encode(question).tolist()
    
    results = collection.query(
        query_embeddings= [query_embedding],
        n_results= min(top_k, total_records)
    )
    
    print("Retrieved distances:", results["distances"][0])
    
    retrieve_documents = results["documents"][0]
    retrieve_distances = results["distances"][0]
    
    distance_threshold = 1.0
    
    filtered_documents = []
    
    print("Retrieved documents:", results["documents"][0])
    
    # for document, distance in zip(
    #     retrieve_documents,
    #     retrieve_distances
    # ):
    #     if distance <= distance_threshold:
    #         filtered_documents.append(document)
            
    # return filtered_documents
    
    return results["documents"][0]


def generate_answer_from_context(question: str, retrieved_chunks: list[str]) -> str:
    
    if not retrieved_chunks:
        return "I couldn't find the relevant information in the documents"
    
    context = "\n\n".join(retrieved_chunks)
    
    prompt = f"""
    You are a helpful assistant answering questions
    based on the provided document context.
    
    Use only the information in the context.
    If the answer is not in the context,
    say that you don't have enough information.
    
    Context:
    {context}
    
    Question:
    {question}
    """
    
    answer = claude_generate_answer(prompt)
    
    return answer
    

# This function sends retrieved chunks and the question to Claude and returns its answer.
def ask_question(question: str) -> str:
    
    retrieved_chunks = retrieve_chunks(question)
    
    return generate_answer_from_context(
        question,
        retrieved_chunks
    )
    
    # filtered_documents = retrieve_chunks(question)
    
    # if not filtered_documents:
    #     return "I couldn't find relevant information in the documents."
    
    # context = "\n\n".join(filtered_documents)
    
    # prompt = f"""
    # You are a helpful assistant answering questions
    # based on the provided document context.
    
    # Use only the information in the context.
    # If the answer is not in the context,
    # say that you don't have enough information.
    
    # Context:
    # {context}
    
    # Question:
    # {question}
    # """
    
    # answer = generate_answer(prompt)
    
    # return answer



if __name__ == "__main__":
    
    question = "Who invented the telephone?"
    
    response = ask_question(question)
    
    print("\nQuestion:")
    print(question)

    print("\nAnswer:")
    print(response)

    