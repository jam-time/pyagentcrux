"""Embedding function for ChromaDB using sentence-transformers."""

import logging

from chromadb import Documents, EmbeddingFunction, Embeddings

from apps.kb.constants import EMBEDDING_MODEL

__all__ = ['SentenceTransformerEF']

logger = logging.getLogger(__name__)


class SentenceTransformerEF(EmbeddingFunction):
    """Lazy-loading embedding function wrapping sentence-transformers."""

    def __init__(self) -> None:
        self._model = None

    @property
    def model_name(self) -> str:
        """Return the configured model name."""
        return EMBEDDING_MODEL

    @property
    def model(self):  # noqa: ANN201
        """Load the embedding model on first access."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info('Loading embedding model: %s', EMBEDDING_MODEL)
            self._model = SentenceTransformer(EMBEDDING_MODEL)
            logger.info('Embedding model loaded')
        return self._model

    def __call__(self, input: Documents) -> Embeddings:
        return self.model.encode(input).tolist()
