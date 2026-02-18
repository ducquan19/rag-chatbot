"""High level RAG service."""

import logging
from typing import Optional
from pathlib import Path

from rag.pdf_loader import PDFLoader
from rag.chroma_store import ChromaStore
from rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)


class RAGService:

    def __init__(
        self,
        pdf_loader: PDFLoader,
        chroma_store: ChromaStore,
        llm,
    ):

        self.pdf_loader = pdf_loader
        self.chroma_store = chroma_store
        self.llm = llm

        self.pipeline: Optional[RAGPipeline] = None

    def index_pdf(self, file_path: str) -> int:

        logger.info(f"Indexing PDF: {file_path}")

        chunks = self.pdf_loader.load_and_process(file_path)

        self.chroma_store.create_or_update(chunks)

        retriever = self.chroma_store.get_retriever()

        self.pipeline = RAGPipeline(
            retriever=retriever,
            llm=self.llm,
        )

        self.pipeline.build()

        return len(chunks)

    def chat(self, question: str) -> str:

        if self.pipeline is None:
            raise ValueError("Pipeline not initialized. Index a PDF first.")

        return self.pipeline.invoke(question)
