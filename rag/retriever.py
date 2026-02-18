from langchain_chroma import Chroma

def build_retriever(docs, embeddings):

    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings
    )

    return vectordb.as_retriever()
