import json
from pathlib import Path
from pdf_rag_chatbot.rag_pipeline import generate_answer_from_context
from pdf_rag_chatbot.retrieval.semantic_search import retrieve_chunks
from pdf_rag_chatbot.claude_client import generate_answer as claude_generate_answer
from pdf_rag_chatbot.retrieval.hybrid_search import hybrid_search
from pdf_rag_chatbot.retrieval.reranker import rerank_chunks

def load_evaluation_dataset():
    dataset_path = Path(__file__).parent / "evaluation_dataset.json"
    
    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)
        
        return dataset
    

def validate_dataset(dataset):
    required_fields = {
        "question",
        "expected_answer",
        "relevant_chunks",
        "expected_behavior"
    }
    
    for index, test_case in enumerate(dataset, start=1):
        missing_fields = required_fields - test_case.keys()
        
        if missing_fields:
            raise ValueError(
                f"Test case {index} is missing: {missing_fields}"
            )
            
        if not isinstance(test_case["question"], str) or not test_case["question"].strip():
            raise ValueError(f"Test case {index}: Invalid question")
        
        if not isinstance(test_case["expected_answer"], str) or not test_case["expected_answer"].strip():
            raise ValueError(f"Test case {index}: Invalid expected answer")
        
        if not isinstance(test_case["relevant_chunks"], list):
            raise ValueError(f"Test case {index}: relevant_chunks must be a list")
        
        if test_case["expected_behavior"] not in ["answer", "reject"]:
            raise ValueError(f"Test case {index}: Invalid expected_behavior") 
        
    print("Dataset validation successful!")
    

def normalize_text(text: str) -> str:
    return " ".join(text.split()).casefold()   

def evaluate_retrieval(dataset, top_k: int=3):
    
    for index, test_case in enumerate(dataset, start=1):
        
        if test_case["expected_behavior"] == "reject":
            print(f"\nTest case {index}: Skipping retrieval metrics (reject case)")
            continue
         
        question = test_case["question"]
        expected_chunks = test_case["relevant_chunks"]
        
        if not expected_chunks:
            print(f"\nTest case {index}: No expected relevant chunks")
            continue
         
        retrieved_chunks = retrieve_chunks(question, top_k=top_k)
         
        normalize_expected = [
             normalize_text(chunk)
             for chunk in expected_chunks
        ]
         
        relevant_retrieved = 0
         
        for retrieved_chunk in retrieved_chunks:
            normalized_retrieved = normalize_text(retrieved_chunk)
             
            if any(
                expected in normalized_retrieved
                for expected in normalize_expected
            ):
                relevant_retrieved += 1
                 
        precision = relevant_retrieved / top_k
        recall = relevant_retrieved / len(expected_chunks)
        
        print(f"\nQuestion: {question}")
        print(f"Retrieved chunks: {len(retrieved_chunks)}")
        print(f"Relevant retrieved: {relevant_retrieved}")
        print(f"Precision@{top_k}: {precision:.2%}")
        print(f"Recall@{top_k}: {recall:.2%}")
         

def evaluate_answer_generation(dataset, top_k: int=3):
    
    faithfulness_score = []
    relevance_score = []
    correctness_score = []
    
    for index, test_case in enumerate(dataset, start=1):
        
        question = test_case["question"] 
        
        retrieved_chunks = retrieve_chunks(
            question,
            top_k=top_k
        ) 
        
        answer = generate_answer_from_context(
            question,
            retrieved_chunks
        ) 
        
        faithfulness_result = evaluate_faithfulness(question, retrieved_chunks, answer) 
        
        relevance_result = evaluate_answer_relevance(question, retrieved_chunks, answer)
        
        correctness_result = evaluate_answer_correctness(question, test_case["expected_answer"], answer)
        
        faithfulness_score.append(
            faithfulness_result["faithfulness_score"]
        )
        
        relevance_score.append(
            relevance_result["relevance_score"]
        )
        
        correctness_score.append(
            correctness_result["correctness_score"]
        )
        
        print(f"\n{'=' * 50}")
        print(f"Test case: {index}")
        print(f"Question: {question}")
        print(f"Retrieved context: {retrieved_chunks}")
        print(f"Generated answer: {answer}")
        print(f"Faithfulness Score: {faithfulness_result['faithfulness_score']}")
        print(f"Explanation: {faithfulness_result['explanation']}")
        print(f"Answer Relevance Score: {relevance_result['relevance_score']}")
        print(f"Explanation: {relevance_result['explanation']}")
        print(f"Answer Correctness Score: {correctness_result['correctness_score']}")
        print(f"Explanation: {correctness_result['explanation']}")
    
    total_cases = len(faithfulness_score)
            
    faithfulness_pass_rate = (
        sum(faithfulness_score) / total_cases * 100
            if total_cases else 0
      )
            
    relevance_pass_rate = (
        sum(relevance_score) / total_cases * 100
        if total_cases else 0
      )
    
    correctness_pass_rate = (
        sum(correctness_score) / len(correctness_score) * 100
        if correctness_score else 0 
        )
    
    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Total test cases: {total_cases}")
    print(f"Faithfulness pass rate: {faithfulness_pass_rate:.2f}%")
    print(f"Answer relevance pass rate: {relevance_pass_rate:.2f}%")
    print(f"Answer Correctness Pass Rate: {correctness_pass_rate:.2f}%")
    
   
def create_faithfulness_prompt(
    question: str,
    context: list[str],
    answer: str
) -> str:
    
    context_text = "\n\n".join(context)
    
    prompt = f"""
    You are an evaluator checking the faithfulness of an AI-generated answer.
    
    Your task is to determine whether every factual claim
    in the generated answer is supported by the provided context.
    
    Do not use your general knowledge to judge whether
    information is factually correct.
    
    Question:
    {question}
    
    Retrieved Context:
    {context_text}
    
    Generated Answer:
    {answer}
    
    Return only valid JSON in this exact format:
    
    {{
        "faithfulness_score": 1,
        "explanation": "Explain your evaluation here."
    }}

    Rules:
    - Score 1 if all factual claims are supported by the context.
    - Score 0 if any factual claim is unsupported or contradicts the context.
    - Ignore formatting and conversational wording.
    """
    
    return prompt
 
 
def evaluate_faithfulness(
    question: str,
    context: list[str],
    answer: str
)  -> dict:
    
    prompt = create_faithfulness_prompt(
        question,
        context,
        answer
    ) 
    
    response = claude_generate_answer(prompt)
    
    response = response.strip()
    
    if response.startswith("```"):
       response = response.split("\n", 1)[1]
       response = response.rsplit("```", 1)[0].strip()
       
    try:
        evaluation_result = json.loads(response)
    except json.JSONDecodeError:
        raise ValueError(f"Claude returned invalid JSON: {response}")

    return evaluation_result


def create_answer_relevant_prompt(
    question: str,
    context: list[str],
    answer: str
) -> str:
    
    context_text = "\n\n".join(context)
    
    prompt = f"""
    You are an evaluator checking the relevancy of an AI- generated answer.
    
    Your task is to determine whether the generated answer directly
    addresses the user's question.
    
    Question:
    {question}
    
    Retrieved Context:
    {context_text}
    
    Answer:
    {answer}
    
    Return only valid JSON in this exact format:
    
    {{
    "relevance_score": 1,
    "explanation": "Explain your evaluation here."
    }}
    
    Rules:
    - Score 1 if the answer directly addresses the question.
    - Score 0 if the answer is irrelevant or doesn't address the question.
    - Ignore whether the answer is factually supported by the context. That's what our faithfulness evaluator checks.
    """
    
    return prompt
    
    
def evaluate_answer_relevance(
    question: str,
    context: list[str],
    answer: str
) -> dict:
    
    prompt = create_answer_relevant_prompt(
        question,
        context,
        answer
    )
    
    response = claude_generate_answer(prompt)
    
    response = response.strip()
    
    if response.startswith("```"):
           response = response.split("\n", 1)[1]
           response = response.rsplit("```", 1)[0].strip()
           
    try:
        evaluation_result = json.loads(response)
    except json.JSONDecodeError:
        raise ValueError(f"Claude returned invalid JSON: {response}")
    
    return evaluation_result
    
    
def create_answer_correctness_prompt(
    question: str,
    expected_answer: str,
    generated_answer: str
) -> str:
    
    prompt= f"""
    Evaluate whether the generated answer is correct
    compared to the expected answer.
    
    Question:
    {question}
    
    Expected Answer
    {expected_answer}
    
    Generated Answer
    {generated_answer}
    
    Return a JSON object
    
    {{
        "correctness_score": 1 or 0,
        "explanation": "Your explanation"
    }}
    
    Rules:
    
    - Accept answers that express the same meaning using different wording.
    - Do not require exact wording.
    - Score 0 if the answer contradicts the expected answer.
    - Do not penalize harmless additional details unless they are incorrect.
    
    - Score 1 if the generated answer conveys the same
    essential facts as the expected answer.

    - Score 0 if it contains incorrect or missing
    essential information.

    - Return only valid JSON.
    """
    
    return prompt
    

def evaluate_answer_correctness(
    question:str,
    expected_answer: str,
    generated_answer: str
) -> dict:
    
    prompt = create_answer_correctness_prompt(question, expected_answer, generated_answer)
    
    response = claude_generate_answer(prompt)
    
    response = response.strip()
    
    if response.startswith("```"):
        response = response.split("\n", 1)[1]
        response = response.rsplit("```", 1)[0].strip()
        
    try:
        evaluation_result = json.loads(response)
    except json.JSONDecodeError:
        raise ValueError(f"Claude returned invalid JSON: {response}")
    
    return evaluation_result


def evaluate_reranking(
    dataset: list[dict],
    candidate_k: int = 10,
    top_k: int=3
):
     for index, test_case in enumerate(dataset, start=1):
        
        question = test_case["question"]
        relevant_chunks = test_case["relevant_chunks"]
        
        # skip questions that should be rejected
        if test_case["expected_behavior"] == "reject":
            continue
        
        # Retrieve candidates using hybrid search
        candidate_chunks = hybrid_search(
            question,
            top_k=candidate_k
        )
        
        before_reranking = candidate_chunks[:top_k]
        
        after_reranking = rerank_chunks(
            question,
            candidate_chunks,
            top_k=top_k
        )
        
        # calculating metrics for both results
        before_metrics = calculate_retrieval_metrics(
            before_reranking,
            relevant_chunks,
            top_k
        )
        
        after_metrics = calculate_retrieval_metrics(
            after_reranking,
            relevant_chunks,
            top_k
        )
        
        print(f"\nTest Case {index}: {question}")
        print("\nBefore Reranking:")
        print(f"Precision@{top_k}: {before_metrics['precision']:.2%}")
        print(f"Recall@{top_k}: {before_metrics['recall']:.2%}")

        print("\nAfter Reranking:")
        print(f"Precision@{top_k}: {after_metrics['precision']:.2%}")
        print(f"Recall@{top_k}: {after_metrics['recall']:.2%}")

        print("-" * 60)


def calculate_retrieval_metrics(
    retrieved_chunks: list[tuple[str, float]],
    relevant_chunks: list[str],
    top_k:int
) -> dict:
    
    normalized_relevant = [
        normalize_text(chunk)
        for chunk in relevant_chunks
    ]
    
    matched_relevant = set()
    relevant_retrieved_count = 0
    
    for document, score in retrieved_chunks:
        
        normalized_document = normalize_text(document)
        
        matched_indices = {
            index
            for index, expected_chunk in enumerate(normalized_relevant)
            if expected_chunk in normalized_document
        }
        
        if matched_indices:
            relevant_retrieved_count += 1
            matched_relevant.update(matched_indices)
            
    precision = relevant_retrieved_count / top_k if top_k else 0
    
    recall = (
        len(matched_relevant) / len(relevant_chunks)
        if relevant_chunks else 0
    )
    
    return {
        "precision": precision,
        "recall": recall
    }
    
  
 
if __name__ == "__main__":
    
    dataset = load_evaluation_dataset()
    
    validate_dataset(dataset)
    
    evaluate_reranking(dataset)
    
    # evaluate_retrieval(dataset, top_k=3)
    
    # evaluate_answer_generation(dataset, top_k=3)
    
    # print("Total test cases:", len(dataset))
    