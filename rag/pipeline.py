"""RAG pipeline module."""

import logging
from typing import Optional, List
from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.schema import Document

logger = logging.getLogger(__name__)


class RAGPipeline:
    """RAG pipeline class."""

    def __init__(self, retriever, llm):
        """Initialize the RAG pipeline.

        Args:
            retriever: The retriever to use for fetching relevant documents.
            llm: The language model to use for generating responses.
        """
        self.retriever = retriever
        self.llm = llm
        self._chain = None

    def build(self):
        """Build the RAG chain."""
        try:
            # Load prompt template from HuggingFace Hub
            logger.info("Loading prompt template from HuggingFace Hub")
            prompt = hub.pull("rlm/rag-prompt")

            self._chain = (
                {
                    "context": self.retriever | self._format_docs,
                    "question": RunnablePassthrough(),
                }
                | prompt
                | self.llm
                | StrOutputParser()
            )

            logger.info("RAG chain built successfully")
            
        except Exception as e:
            logger.error("Error building RAG chain: %s", e)
            raise

    def _format_docs(self, docs: List[Document]) -> str:
        """Format retrieved documents into a single string.
        Args:
            docs: List of retrieved documents
        Returns:
            A formatted string of the documents.
        """
        formatted = []

        for d in docs:
            source = d.metadata.get("source", "")
            page = d.metadata.get("page", "")
            formatted.append(
                f"[source={source} page={page}]\n{d.page_content}"
            )

        return "\n\n".join(formatted)

    def invoke(self, question: str) -> str:
        """Invoke the RAG chain with a question.

        Args:
            question: The question to ask the RAG system.

        Returns:
            The generated response from the RAG system.
        """
        if self._chain is None:
            self.build()

        try:
            response = self._chain.invoke({"question": question})

            if 'Answer:' in response:
                answer = response.split('Answer:')[1].strip()
            else:
                answer = response.strip()

            return answer

        except Exception as e:
            logger.error("Error invoking RAG chain: %s", e)
            raise

    def get_context(self, question: str) -> List[Document]:
        """Get the retrieved context for a given question.

        Args:
            question: The question to retrieve context for.
        Returns:
            List of retrieved documents.
        """
        try:
            return self.retriever.invoke(question)
        except Exception as e:
            logger.error("Error retrieving context: %s", e)
            raise
