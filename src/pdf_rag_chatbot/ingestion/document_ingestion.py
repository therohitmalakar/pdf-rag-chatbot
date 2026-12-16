import hashlib
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from pdf_rag_chatbot.ingestion.document_processor import process_pdf

#load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

#Connect chromadb  persistent client
client = chromadb.PersistentClient("./chroma_db")

#use the same collection
collection = client.get_or_create_collection(
    name= "pdf_documents"
)


def ingest_pdf(
    pdf_path: str,
    ):
    
    #step-1 extract and split the pdf text
    chunks = process_pdf(pdf_path)
    
    if not chunks:
        print("No text found in the pdf")
        return
    
    #step-2 generate embeddings for all chunks
    embeddings = model.encode(chunks).tolist()
    
    
    #step-3 generate a stable document id
    file_hash = hashlib.sha256(
        Path(pdf_path).read_bytes()
    ).hexdigest()[:16]
    
    #step-4 generate unique IDs for each chunk
    ids = [
        f"{file_hash}_chunk_{index}"
        for index in range(len(chunks))
    ]
    
    #step-5 Attach metadata to each chunk
    metadatas = [
        {
            "source": Path(pdf_path).name,
            "chunk_index": index
        }
        for index in range(len(chunks))
    ]
    
    #step-6 Store everything in ChromaDB
    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )
    
    print("PDF ingestion completed!")
    print("Total chunks:", len(chunks))
    print("Total records in collection:", collection.count())
    
    
if __name__ == "__main__":
 ingest_pdf("documents/rohit.pdf")