from sentence_transformers import SentenceTransformer
from rag.config import EMBEDDING_MODEL
from rag.logger import get_logger
logger = get_logger(__name__)
from rag.exceptions import EmbeddingError
def load_model():
    try:
        model = SentenceTransformer(EMBEDDING_MODEL)

    except (OSError, RuntimeError, ValueError) as e:
        raise EmbeddingError("Failed to load embedding model") from e
    logger.info("Embedding model loaded successfully")
    return model

def generate_embeddings(model, text):
    if not text:
            raise EmbeddingError("Input text cannot be empty")
    
    try:
      embeddings = model.encode(text)

    except(OSError, RuntimeError, ValueError , TypeError) as e:
        raise EmbeddingError("Failed to generate Embeddings") from e
    logger.info("Embeddings generated successfully")
    logger.debug("Embedding shape: %s", embeddings.shape)
    return embeddings