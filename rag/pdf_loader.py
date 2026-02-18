"""PDF Loader and Chunker."""

import logging
from typing import List, Dict, Any
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


class PDFLoader:
    """Load and split PDF documents into semantic chunks."""

    def __init__(self, embeddings: HuggingFaceEmbeddings, chunk_config: Dict[str, Any]):
        """Initialize the PDF loader.

        Args:
            embeddings: The embeddings model to use for semantic chunking
            chunk_config: Configuration for the semantic chunker
        """
        self.embeddings = embeddings
        self.chunk_config = chunk_config
        self.splitter = self._create_splitter()

    def _create_splitter(self):
        """Create a semantic chunker with the given configuration."""
        return SemanticChunker(
            embeddings=self.embeddings,
            **self.chunk_config,
            add_start_index=True,
        )

    def load_pdf(self, file_path: str) -> List[Document]:
        """Load a PDF document and return it as a list of Documents.

        Args:
            file_path: The path to the PDF file
        Returns:
            A list of Documents representing the PDF content
        """
        logger.info(f"Loading PDF document from: {file_path}")

        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages from PDF: {file_path}")
            return documents
        except Exception as e:
            logger.error(f"Failed to load PDF: {e}")
            raise

    def process_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into semantic chunks.

        Args:
            documents: List of documents to split

        Returns:
            List of chunked documents
        """
        # Preprocess documents if needed
        processed_docs = self._preprocess_documents(documents)

        # Chunk documents
        chunks = self.splitter.split_documents(processed_docs)
        logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")
        return chunks

    def load_and_process(self, file_path: str) -> List[Document]:
        """Load a PDF and split it into semantic chunks.

        Args:
            file_path: The path to the PDF file
        Returns:
            A list of chunked documents representing the PDF content
        """
        documents = self.load_pdf(file_path)
        return self.process_documents(documents)

    def _preprocess_documents(self, documents: List[Document]) -> List[Document]:
        """Preprocess documents before chunking.

        Args:
            documents: List of documents to preprocess

        Returns:
            List of preprocessed documents
        """
        processed = []

        for doc in documents:
            # Example preprocessing: strip whitespace from text
            content = doc.page_content.strip()

            if not content:
                logger.warning(f"Skipping empty document: {doc.metadata}")
                continue

            # Remove excessive whitespace
            content = " ".join(content.split())

            # Create new document with cleaned content
            processed_doc = Document(
                page_content=content,
                metadata=doc.metadata,
            )

            processed.append(processed_doc)

        return processed
