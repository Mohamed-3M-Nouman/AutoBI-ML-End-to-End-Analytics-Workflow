# DataMind AI — AutoBI-ML End-to-End Analytics Workflow

An autonomous Machine Learning agentic workflow built with LangGraph, LangChain, and Streamlit. DataMind is designed to assist with the entire data science lifecycle, from data exploration and cleaning to model building, visualization, and complete project exportation.

## 🚀 Project Overview

DataMind operates as a stateful AI engineer that can:
- **Analyze Datasets:** Load and explore data using `pandas`.
- **Build ML Pipelines:** Train and evaluate models using `scikit-learn`.
- **RAG-Enabled Wisdom:** Search local machine learning documentation (PDFs) for theoretical guidance.
- **Self-Healing:** Autonomously debug code errors and suggest package installations.
- **Export Projects:** Generate standalone Streamlit apps and `requirements.txt` for completed workflows.

### Core Technologies
- **Frameworks:** LangChain, LangGraph (State machine & Persistence).
- **LLM Providers:** Google Gemini (via `langchain-google-genai`), Ollama (for local execution).
- **Vector Database:** ChromaDB (storing embeddings of ML textbooks).
- **UI:** Streamlit.
- **ML Stack:** Pandas, Matplotlib, Scikit-learn, Sentence-Transformers.

---

## 🛠️ Building and Running

### Prerequisites
- Python 3.9+
- [Ollama](https://ollama.com/) (if using local models like `gemma4:e2b` or `nomic-embed-text`)
- Google Gemini API Key (if using Gemini models)

### Installation
1.  **Clone the repository.**
2.  **Set up environment variables:** Create a `.env` file in the root directory.
    ```env
    GOOGLE_API_KEY=your_gemini_api_key
    MODEL_PROVIDER=ollama # or "gemini"
    OLLAMA_MODEL=gemma4:e2b
    GEMINI_MODEL=gemini-2.0-flash-exp
    ```
3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### Running the Application
- **Start the Streamlit UI:**
  ```bash
  streamlit run app_ui.py
  ```
  *(Alternatively, run the provided `Streamlit App.bat` file on Windows).*

- **Initialize/Update the Vector Database:**
  If you add new PDFs to the `Doc Done/` folder, run:
  ```bash
  python vector_db_setup.py
  ```

---

## 📂 Directory Structure

- `main_agent.py`: Core logic for the LangGraph agent and tool definitions.
- `app_ui.py`: Streamlit-based chat interface and session management.
- `vector_db_setup.py`: Script for processing documentation into the Chroma vector store.
- `workspace/`: Target directory for all agent outputs (plots, datasets, generated projects).
- `chroma_db/`: Persistent storage for the vector database.
- `Doc Done/`: Source directory for ML textbooks and documentation (PDF format).
- `memory.sqlite`: Persistent storage for agent conversation threads.

---

## 📝 Development Conventions

- **Stateful execution:** The agent's Python environment (`execute_python_code`) is persistent across messages within a session.
- **The Dry-Run Rule:** The agent is instructed to ALWAYS test code execution via `execute_python_code` before attempting to write a permanent project file with `create_project_file`.
- **RAG-First Strategy:** For complex ML architecture questions, the agent should prioritize searching the local vector DB (`search_ml_docs`) to ensure accuracy.
- **Workspace Isolation:** All generated files, logs, and temporary data must be stored within the `./workspace/` directory.
- **Error Handling:** The agent follows a strict self-healing protocol, using diagnostic code to inspect variables before attempting a fix.

---

## 🧪 Tools and Capabilities

1.  **`execute_python_code`**: Runs arbitrary Python code. Variables persist.
2.  **`search_ml_docs`**: Queries the Chroma vector DB for ML theory.
3.  **`install_python_package`**: Installs pip packages (requires user confirmation).
4.  **`create_project_file`**: Saves generated code/files to the `workspace/` folder.
