from pdf_rag_chatbot.claude_client import generate_answer as claude_generate_answer
from pdf_rag_chatbot.retrieval.hybrid_search import hybrid_search
from pdf_rag_chatbot.retrieval.reranker import rerank_chunks


def generate_answer_from_context(
    question: str, retrieved_chunks: list[tuple[str, str, float]]
    ) -> str:
    
    if not retrieved_chunks:
        return "I couldn't find the relevant information in the documents"
    
    context = "\n\n".join(
        document for chunk_id, document, score in retrieved_chunks
    )
    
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
    
    retrieved_chunks = hybrid_search(question, top_k=10)
    
    reranked_chunks = rerank_chunks(
        question,
        retrieved_chunks,
        top_k=3
    )
    
    return generate_answer_from_context(
        question,
        reranked_chunks
    )


if __name__ == "__main__":
    
    question = "Which database has Rohit used in his backend projects"
    
    response = ask_question(question)
    
    print("\nQuestion:")
    print(question)

    print("\nAnswer:")
    print(response)

    