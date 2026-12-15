from pypdf import PdfReader
from rag.logger import get_logger
from rag.exceptions import PDFExtractionError, ChunkingError
from pypdf.errors import PdfReadError

logger = get_logger(__name__)

def extract_text(pdf_path):
    try:
        reader = PdfReader(pdf_path)

        full_text = ""

        for page in reader.pages:
            text = page.extract_text() or ""
            full_text += text + "\n"

    except FileNotFoundError as e:
        raise PDFExtractionError("PDF file not found") from e

    except PdfReadError as e:
        raise PDFExtractionError("Unable to read PDF file") from e

    except OSError as e:
        raise PDFExtractionError("Unable to access PDF file") from e

    if not full_text.strip():
        raise PDFExtractionError("No text can be extracted from PDF")

    logger.info("PDF extracted successfully")

    return full_text 

def chunk_text(text, chunk_size, overlap):
    if chunk_size <= 0:
        raise ChunkingError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ChunkingError("Overlap must be non-negative and smaller than chunk size")

    words = text.split()

    chunks = []

    for word in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[word:word + chunk_size])

        if chunk.strip():
            chunks.append(chunk)
    if not chunks:
        raise ChunkingError("No chunks were generated")        

    logger.info("Total chunks: %d", len(chunks))
    return chunks