class RAGError(Exception):
    pass


class PDFExtractionError(RAGError):
    pass


class ChunkingError(RAGError):
    pass


class EmbeddingError(RAGError):
    pass


class VectorStoreError(RAGError):
    pass


class RetrievalError(RAGError):
    pass


class EmptyQuestionError(RAGError):
    pass


class GenerationError(RAGError):
    pass


class ConfigurationError(RAGError):
    pass