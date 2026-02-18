"""Embeddings model module."""

import torch
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
import logging
from typing import Optional


logger = logging.getLogger(__name__)


class EmbeddingsModel:
    """Wrapper for embeddings model."""

    def __init__(self, model_name: str):
        """Initialize the embeddings model.

        Args:
            model_name: The name of the HuggingFace model to use for embeddings.
        """

        self.model_name = model_name
        self._embeddings: Optional[HuggingFaceEmbeddings] = None

    def load(self) -> HuggingFaceEmbeddings:
        """Load the embeddings model.

        Returns:
            The loaded HuggingFaceEmbeddings model.
        """

        if self._embeddings is None:
            logger.info(f"Loading embeddings model: {self.model_name}")
            try:
                self._embeddings = HuggingFaceEmbeddings(
                    model_name=self.model_name,
                    model_kwargs={
                        "device": "cuda" if torch.cuda.is_available() else "cpu"
                    },
                    encode_kwargs={"normalize_embeddings": True},
                )
                logger.info("Embeddings model loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load embeddings model: {e}")
                raise
        return self._embeddings

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        """Get the embeddings model.

        Returns:
            The HuggingFaceEmbeddings model.
        """

        if self._embeddings is None:
            return self.load()
        return self._embeddings
