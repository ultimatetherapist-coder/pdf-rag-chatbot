from sentence_transformers import SentenceTransformer
from rag.config import EMBEDDING_MODEL
from rag.logger import get_logger
logger = get_logger(__name__)
def load_model():
    model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info("Embedding model loaded successfully")
    return model

def generate_embeddings(model, text):
    embeddings = model.encode(text)
    logger.info("Embeddings generated successfully")
    logger.debug("Embedding shape: %s", embeddings.shape)
    return embeddings