from pypdf import PdfReader


def extract_text(pdf_path: str) -> str:
    
    reader = PdfReader(pdf_path)
    
    extracted_text = ""
    
    for page_number, page in enumerate(reader.pages, start=1):
        
        page_text = page.extract_text()
        
        if page_text:
            extracted_text += page_text + "\n"
            
    return extracted_text


if __name__ == "__main__":
    text = extract_text("documents/rohit.pdf")
    print(text)