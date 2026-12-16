import chromadb
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")


client = chromadb.PersistentClient(path="./chroma_db")


collection = client.get_or_create_collection(
    name="pdf_documents"
)

chunks = [
    "FastAPI is a Python framework for building APIs.",
    "PostgreSQL is a relational database.",
    "Docker is used for containerization."
]

embeddings = model.encode(chunks)


collection.add(
    ids=["chunk_1", "chunk_2", "chunk_3"],
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=[
        {"page": 1, "source": "sample.pdf"},
        {"page": 2, "source": "sample.pdf"},
        {"page": 3, "source": "sample.pdf"}
    ]
)

query = "What technology helps package applications into containers?"

query_embedding = model.encode(query).tolist()


results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2
)

retrieved_documents = results["documents"][0]

context = "\n\n".join(retrieved_documents)

print("\nRetrieved Context:")
print(context)

print("\nComplete Search Results:")
print(results)
print("\n Retrieved Documents:")


for document in results["documents"][0]:
    print(document)
    print("-"*50)