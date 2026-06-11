# 🧠 DataMind AI — AutoBI-ML End-to-End Analytics Workflow

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/Framework-LangChain%20%2F%20LangGraph-6b5b95.svg?style=for-the-badge)](https://github.com/langchain-ai/langgraph)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Ollama](https://img.shields.io/badge/Local%20LLM-Ollama-black.svg?style=for-the-badge)](https://ollama.com/)
[![Gemini](https://img.shields.io/badge/Cloud%20LLM-Google%20Gemini-orange.svg?style=for-the-badge)](https://ai.google.dev/)

DataMind AI is an autonomous, stateful Machine Learning engineer and agentic workflow. Built with **LangGraph**, **LangChain**, and a custom **Streamlit** dashboard, DataMind assists with the entire data science lifecycle. It can ingest raw data, execute cleaning/EDA, perform feature engineering, train/evaluate ML models, answer methodology questions using a local vector store of ML literature (RAG), self-heal syntax and runtime errors, and export standalone apps into a sandbox workspace.

---

## 🚀 Key Capabilities

*   📊 **Autonomous EDA:** Automatically loads data formats (`.csv`, `.xlsx`, `.json`, `.parquet`), inspects structure, handles missing values, and visualizes distributions without requiring manual user input.
*   ⚙️ **Stateful Coding Environment:** Runs a persistent python runner (`execute_python_code`) keeping variables, models, and dataframes in memory across conversation turns.
*   🛠️ **Infinite Self-Healing Protocol:** Autonomously reads traceback logs on code failure, constructs diagnostic code to inspect state parameters, and corrects its own code recursively.
*   📚 **RAG-First Theoretical Wisdom:** Automatically searches standard ML textbooks stored in a vector store (`chroma_db`) to apply best-practice modeling pipelines and avoid hallucinated procedures.
*   📦 **Clean Project Scaffolding:** Generates production-ready standalone scripts and Streamlit apps (complete with their own `requirements.txt`) directly in the workspace, bypassing joblib/pickle dependencies.

---

## 🏗️ Architecture & Component Design

```mermaid
graph TD
    User([User Streamlit App]) -->|Chat / Upload Dataset| StreamlitUI[Streamlit UI / Session Manager]
    StreamlitUI -->|Query + File Reference| MainAgent[LangGraph State Graph Router]
    MainAgent -->|Agent Loop / SQLite Checkpoint| SQLiteMemory[(memory.sqlite)]
    
    subgraph Stateful Tool Environment
        MainAgent -->|Execute Python Code| PyRunner[Stateful Python Exec]
        MainAgent -->|Theoretical ML Queries| RAGSearch[Chroma RAG Lookup]
        MainAgent -->|Package Installer| PipInstaller[Safe Pip Package Installer]
        MainAgent -->|Scaffold App Code| FileExporter[Workspace Project Exporter]
    end

    PyRunner -->|Interactive Charts| Workspace[./workspace]
    FileExporter -->|Standalone Streamlit / requirements.txt| Workspace
    RAGSearch -->|Retrieves Embeddings| ChromaDB[(./chroma_db)]
```

### 1. The Streamlit Web UI (`app_ui.py`)
Provides a web-based UI matching a modern IDE chat window:
*   **Persistent Sessions:** Isolates python variables and chats per session.
*   **Dynamic Chat History:** Supports naming chats using LLM prompts, switching threads, and deleting old threads dynamically.
*   **Tool Trace Logging:** Formats execution trace outputs (like raw python script executions and outputs) cleanly directly into the chat stream.

### 2. LangGraph Agent Engine (`main_agent.py`)
Orchestrates the LLM and the execution logic:
*   **State Machine:** Implements a circular `agent -> should_continue -> action -> agent` state loop.
*   **Checkpointer:** Uses an SQLite DB checkpointer (`memory.sqlite`) to store message histories per thread, ensuring user chats can be resumed across restarts.
*   **Dry-Run Rule:** Enforces pre-flight checking. The agent must test imports and execution via `execute_python_code` and achieve a success status before writing files to disk via `create_project_file`.

### 3. Parallelized RAG Pipeline (`vector_db_setup.py`)
Builds and maintains the database of textbooks (`./docs`):
*   **Parallel Embeddings:** Generates embeddings using Ollama (multithreaded batches), HuggingFace (GPU/CPU single call), or Google Gemini (delayed API batches to respect free tier RPM limits).
*   **SQLite Lock Guard:** Implements a custom `PrecomputedEmbeddings` manager to sequentialize DB writes while generating embeddings in parallel to bypass concurrency limits.

---

## 📂 Project Directory Structure

```bash
├── Doc Done/                  # Repository of source machine learning textbooks (PDF format)
├── doc not done/              # Incoming PDFs to be curated/processed
├── docs/                      # Active PDF folder indexed by vector_db_setup.py
├── chroma_db/                 # Chroma Vector Database persistent files
├── workspace/                 # Sandboxed runtime folder (agent output plots, code, logs)
│   ├── history/               # Saved session logs and session registry json
│   └── [session_id]/          # Temporary uploaded datasets per session
├── main_agent.py              # LangGraph state machine, system prompts, and core tools
├── app_ui.py                  # Streamlit chat interface and dashboard
├── vector_db_setup.py         # Threaded PDF parsing and Vector DB setup pipeline
├── requirements.txt           # Main project dependency manifest
├── Streamlit App.bat          # Startup script for Windows environment
└── memory.sqlite              # LangGraph sqlite checkpointer storage
```

---

## 🛠️ Installation & Setup

### Prerequisites
1.  **Python 3.9+** must be installed on your system.
2.  **Ollama** (Optional, required for offline models):
    *   Download and install [Ollama](https://ollama.com/).
    *   Pull the embedding model: `ollama pull nomic-embed-text`
    *   Pull the local chat model (e.g. Gemma): `ollama pull gemma4:e2b` (or whichever local LLM you prefer).
3.  **Google Gemini API Key** (Required if using Gemini LLMs or Google embeddings).

### Installation Steps

1.  **Clone this repository** to your local machine.
2.  **Install project requirements:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Configure environment variables:**
    Create a file named `.env` in the root of the project and add:
    ```env
    # Google API Key for cloud access
    GOOGLE_API_KEY=your_gemini_api_key_here

    # Model configuration provider: "gemini" or "ollama"
    MODEL_PROVIDER=gemini

    # Model identifiers
    GEMINI_MODEL=gemini-2.0-flash-exp
    OLLAMA_MODEL=gemma4:e2b
    ```

---

## 🚀 Running the Application

### 1. Launch the Chat Interface
You can start the Streamlit dashboard in one of two ways:

*   **Via Windows Batch Script (Recommended):**
    Double-click the **`Streamlit App.bat`** file. It checks if Ollama is running, starts it in the background if needed, and launches the Streamlit interface.
*   **Via Command Line:**
    ```bash
    streamlit run app_ui.py
    ```

### 2. Populate/Update the Vector DB (RAG)
If you add new documentation or textbooks (PDF format) to the `./docs/` folder, build or update the Chroma Vector Database by running:
```bash
python vector_db_setup.py
```

> [!IMPORTANT]
> **Embedding Alignment:** By default, `main_agent.py` connects to the Vector Database using Google's embeddings model (`models/text-embedding-004`). If you setup the database using a different provider in `vector_db_setup.py` (e.g. `EMBEDDING_PROVIDER = "ollama"`), ensure you update `_get_vector_store` in `main_agent.py` to match the same embedding function, otherwise vector lookups will yield incorrect similarity matches.

### 3. Using Generated Projects in the Workspace
When DataMind builds standalone Streamlit apps or python scripts for you (e.g. `app.py`, `dashboard.py`):
1.  Check the path outputted by the agent. It is located inside the `./workspace/` directory.
2.  Open your terminal and run the custom file:
    ```bash
    streamlit run workspace/app.py
    ```
