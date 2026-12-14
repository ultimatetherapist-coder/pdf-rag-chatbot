from pypdf import PdfReader
from rag.logger import get_logger

logger = get_logger(__name__)

def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text() or ""
        full_text += text + "\n"

    if not full_text.strip():
        raise ValueError("No text can be extracted from pdf")
    logger.info("PDF extracted successfully")
    return full_text 

def chunk_text(text, chunk_size, overlap):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be non-negative and smaller than chunk size")

    words = text.split()

    chunks = []

    for word in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[word:word + chunk_size])

        if chunk.strip():
            chunks.append(chunk)

    logger.info("Total chunks: %d", len(chunks))
    return chunks