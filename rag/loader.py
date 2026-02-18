from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker

def load_and_split(pdf_path, embeddings):

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = SemanticChunker(
        embeddings=embeddings,
        min_chunk_size=500
    )

    docs = splitter.split_documents(documents)
    return docs
