# 🤖 RAG Chatbot (PDF Assistant)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=LangChain&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)

An intelligent, local Question-Answering system capable of digesting PDF documents and providing accurate, context-aware responses. Built with **Streamlit**, **LangChain**, and local LLMs (Vicuna), this project prioritizes privacy and performance.

---

## 📖 Introduction

The **RAG Chatbot** allows users to upload PDF documents and instantly chat with them. By leveraging **Retrieval-Augmented Generation (RAG)**, the system breaks down documents into semantic chunks, indexes them into a vector database, and retrieves relevant context to answer user queries with high precision.

It is designed to run locally, ensuring data privacy and leveraging powerful open-source models like `lmsys/vicuna-7b-v1.5` for reasoning and `bkai-foundation-models/vietnamese-bi-encoder` for multilingual (Vietnamese/English) embedding support.

## ✨ Key Features

- **📄 Smart PDF Parsing**: Automatic loading and semantic splitting of PDF documents.
- **🧠 Local Intelligence**: Runs completely offline using quantized local LLMs (4-bit quantization supported).
- **🔎 Efficient Retrieval**: Utilizes **ChromaDB** for fast, local vector storage and retrieval.
- **💬 Conversational UI**: A clean, responsive chat interface built with **Streamlit**, featuring history tracking and session management.
- **⚡ Optimized Performance**: Configurable chunking types (percentile-based) and buffer sizes for optimal context window usage.

## 🏗️ Architecture

The system follows a standard RAG pipeline architecture:

```mermaid
flowchart TD
    subgraph User Interaction
        U[User] --> UI[Streamlit Interface]
        UI --> U
    end

    subgraph "Data Ingestion (Offline/On-Demand)"
        PDF[PDF File] --> Loader[PDF Loader]
        Loader --> Splitter[Semantic Chunker]
        Splitter --> Embed[Embedding Model]
        Embed --> DB[(ChromaDB Vector Store)]
    end

    subgraph "RAG Inference Flow"
        UI -->|Question| Service[RAG Service]
        Service -->|Query| Retriever[Retriever]
        Retriever -->|Lookup| DB
        DB -->|Context Docs| Retriever
        Retriever -->|Context + Query| Pipeline[LLM Core]
        Pipeline -->|Answer| UI
    end

    style UI fill:#ff4b4b,stroke:#333,stroke-width:2px,color:#fff
    style DB fill:#ff9900,stroke:#333,stroke-width:2px,color:#fff
    style Pipeline fill:#00cc00,stroke:#333,stroke-width:2px,color:#fff
```

1.  **Ingestion**: PDFs are loaded, cleaned, and split into semantic chunks.
2.  **Indexing**: Chunks are embedded and stored in ChromaDB.
3.  **Retrieval**: User questions trigger a semantic search to find relevant document chunks.
4.  **Generation**: The LLM synthesizes an answer using the retrieved context and the user's question.

## 🚀 Installation

### Prerequisites
- **Python 3.12+**
- **NVIDIA GPU** (Recommended for local LLM inference) with CUDA drivers installed.
- **Git**

### Steps

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/ducquan19/rag-chatbot.git
    cd rag-chatbot
    ```

2.  **Install Dependencies**

    This project uses `uv` for fast package management, but standard `pip` works as well.

    **Option A: Using `uv` (Recommended)**
    ```bash
    # Install uv if you haven't
    pip install uv

    # Sync dependencies
    uv sync
    ```

    **Option B: Using `pip`**
    ```bash
    # Create a virtual environment
    python -m venv .venv
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate

    # Install from pyproject.toml
    pip install .
    ```

## 🏃 Running the Application

1.  **Activate your environment** (if not already active).
    ```bash
    source .venv/bin/activate # Windows: .venv\Scripts\activate
    ```

2.  **Start the Streamlit App**
    ```bash
    streamlit run app.py
    ```

3.  **Access the UI**
    Open your browser and navigate to `http://localhost:8501`.

## ⚙️ Configuration

Key settings can be modified in `config/config.py`:

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `EMBEDDING_MODEL_NAME` | `bkai-foundation-models...` | HuggingFace model for embeddings. |
| `LLM_MODEL_NAME` | `lmsys/vicuna-7b-v1.5` | Local LLM for generation. |
| `CHUNK_CONFIG` | `{"min_chunk_size": 500...}` | Settings for the semantic text splitter. |
| `LLM_CONFIG` | `{"temperature": 0.7...}` | Generation parameters (creativity, length). |
| `QUANTIZATION_CONFIG` | 4-bit config | Memory optimization settings for the LLM. |

## 📂 Folder Structure

```
rag-chatbot/
├── app.py                 # 🚀 Main entry point (Streamlit UI)
├── config/
│   └── config.py          # ⚙️ Global configuration
├── rag/
│   ├── chroma_store.py    # 🗄️ Vector database management
│   ├── pdf_loader.py      # 📄 PDF processing and chunking
│   └── pipeline.py        # 🔗 RAG chain construction
├── services/
│   └── rag_service.py     # 🧠 High-level business logic
├── models/                # 🤖 Model wrappers (LLM, Embeddings)
├── data/                  # 💾 Local data storage (ChromaDB persistence)
├── pyproject.toml         # 📦 Dependency definitions
└── README.md              # 📖 Project documentation
```

## 🤝 Contribution

Contributions are welcome! Please follow these steps:

1.  Fork the repository.
2.  Create a feature branch (`git checkout -b feature/AmazingFeature`).
3.  Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4.  Push to the branch (`git push origin feature/AmazingFeature`).
5.  Open a Pull Request.

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

## 🛣️ Roadmap

- [ ] **Multi-File Support**: Allow indexing multiple PDFs simultaneously.
- [ ] **Model Selection**: UI dropdown to switch between different local models.
- [ ] **Docker Support**: Containerized deployment for easier setup.
- [ ] **Chat Persistence**: Save and load chat history across sessions.
