import numpy as np
from sentence_transformers import SentenceTransformer



model = SentenceTransformer("all-MiniLM-L6-v2")


chunks = [
     "FastAPI is a Python framework for building APIs.",
    "PostgreSQL is a relational database.",
    "Docker is used for containerization."
]

query = "What technology helps package applications into containers?"

chunk_embeddings = model.encode(chunks)
query_embeddings = model.encode(query)



#function to calculate cosine similarity

def cosine_similarity(vector_a, vector_b):
    
    dot_product = np.dot(vector_a, vector_b)
    
    magnitude_a = np.linalg.norm(vector_a)
    magnitude_b = np.linalg.norm(vector_b)
    
    return dot_product / (magnitude_a * magnitude_b)


#compare query embedding with every chunk embedding

similarity_scores = []

for chunk_embedding in chunk_embeddings:
    similarity = cosine_similarity(query_embeddings, chunk_embedding)
    similarity_scores.append(similarity)
    
#number of chunk to retrieve
top_k = 2

#get indices of the top K similarity scores

top_indices = np.argsort(similarity_scores)[-top_k:][::-1]

print("\n Retrieved Chunks:")


for index in top_indices:
    print(f"Chunk: {chunks[index]}")
    print(f"Similarity {similarity_scores[index]:.4f}")
    print("-"*50)