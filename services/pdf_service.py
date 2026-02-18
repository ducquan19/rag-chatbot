import tempfile
import os
from rag.loader import load_and_split
from rag.retriever import build_retriever
from rag.pipeline import build_rag_chain

def process_pdf(uploaded_file, embeddings, llm):

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        path = tmp.name

    docs = load_and_split(path, embeddings)
    retriever = build_retriever(docs, embeddings)
    rag_chain = build_rag_chain(retriever, llm)

    os.unlink(path)

    return rag_chain, len(docs)
