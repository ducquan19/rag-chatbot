"""Streamlit App - UI Layer Only."""

import streamlit as st
import tempfile
import os
import time
import logging

from config.config import (
    EMBEDDING_MODEL_NAME,
    LLM_MODEL_NAME,
    CHUNK_CONFIG,
    LLM_CONFIG,
    QUANTIZATION_CONFIG,
    APP_CONFIG,
)

from models.llm import LanguageModel
from models.embeddings import EmbeddingsModel
from rag.pdf_loader import PDFLoader
from rag.chroma_store import ChromaStore
from services.rag_service import RAGService

logger = logging.getLogger(__name__)


if "rag_service" not in st.session_state:
    st.session_state.rag_service = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""


@st.cache_resource
def load_rag_service():

    embeddings_model = EmbeddingsModel(EMBEDDING_MODEL_NAME)

    llm_model = LanguageModel(
        model_name=LLM_MODEL_NAME,
        llm_config=LLM_CONFIG,
        quantization_config=QUANTIZATION_CONFIG,
    )

    pdf_loader = PDFLoader(
        embeddings=embeddings_model.embeddings,
        chunk_config=CHUNK_CONFIG,
    )

    chroma_store = ChromaStore(
        embeddings=embeddings_model.embeddings,
        persist_directory="./data/chroma",
        collection_name="pdf_collection",
    )

    rag_service = RAGService(
        pdf_loader=pdf_loader,
        chroma_store=chroma_store,
        llm=llm_model.llm,
    )

    return rag_service


def add_message(role, content):

    st.session_state.chat_history.append(
        {"role": role, "content": content, "timestamp": time.time()}
    )


def clear_chat():
    st.session_state.chat_history = []


def display_chat():

    if st.session_state.chat_history:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.write(message["content"])
    else:
        with st.chat_message("assistant"):
            st.write("Xin chào! Upload file PDF và bắt đầu đặt câu hỏi nhé! 😊")


def main():

    st.set_page_config(
        page_title="PDF RAG Assistant",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("PDF RAG Assistant")

    # Load backend service
    if st.session_state.rag_service is None:

        with st.spinner("⏳ Đang tải AI models..."):
            st.session_state.rag_service = load_rag_service()

        st.success("✅ Models đã sẵn sàng!")
        st.rerun()

    rag_service = st.session_state.rag_service

    # =========================
    # SIDEBAR
    # =========================

    with st.sidebar:

        st.subheader("📄 Upload tài liệu")
        uploaded_file = st.file_uploader("Chọn file PDF", type="pdf")

        if uploaded_file:

            if st.button("🔄 Xử lý PDF", use_container_width=True):

                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    path = tmp.name

                with st.spinner("Đang xử lý PDF..."):

                    num_chunks = rag_service.index_pdf(path)

                    os.unlink(path)

                    st.session_state.pdf_processed = True
                    st.session_state.pdf_name = uploaded_file.name

                    clear_chat()
                    add_message(
                        "assistant",
                        f"✅ Đã xử lý **{uploaded_file.name}**!\n\n📊 {num_chunks} chunks.",
                    )

                st.rerun()

        if st.session_state.pdf_processed:
            st.success(f"📄 {st.session_state.pdf_name}")
        else:
            st.info("📄 Chưa có tài liệu")

        st.markdown("---")

        if st.button("🗑️ Xóa lịch sử chat"):
            clear_chat()
            st.rerun()

    # =========================
    # CHAT UI
    # =========================

    display_chat()

    if st.session_state.pdf_processed:

        user_input = st.chat_input("Nhập câu hỏi...")

        if user_input:

            add_message("user", user_input)

            with st.chat_message("assistant"):
                with st.spinner("Đang suy nghĩ..."):

                    try:
                        answer = rag_service.chat(user_input)
                        st.write(answer)
                        add_message("assistant", answer)

                    except Exception as e:
                        err = f"Lỗi: {str(e)}"
                        st.error(err)
                        add_message("assistant", err)
    else:
        st.chat_input("Upload PDF trước...", disabled=True)


if __name__ == "__main__":
    main()
