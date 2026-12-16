from pdf_rag_chatbot.ingestion.text_chunker import chunk_text
from pdf_rag_chatbot.ingestion.pdf_reader import extract_text


def process_pdf(pdf_path: str) -> list[str]:
    
    #step-1 extract text from pdf
    extracted_text = extract_text(pdf_path)
    
    #step-2 split extracted text into chunks
    
    chunks = chunk_text(
        extracted_text,
        chunk_size=200,
        overlap=50
    )
    
    return chunks


if __name__ == "__main__":
    
    chunks = process_pdf("documents/rohit.pdf")
    
    print("Total chunks", len(chunks))
    
    for index, chunk in enumerate(chunks, start=1):
         print(f"\nChunk {index}:")
         print(chunk)