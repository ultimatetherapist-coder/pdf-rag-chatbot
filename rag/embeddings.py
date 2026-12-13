from sentence_transformers import SentenceTransformer
from rag.config import EMBEDDING_MODEL
def load_model():
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("Embedding model loaded successfully")
    return model

def generate_embeddings(model, text):
    embeddings = model.encode(text)
    print("Embeddings generated successfully")
    print("Embedding shape:", embeddings.shape)
    return embeddings