import os
import subprocess
import sys
import atexit
import threading
from io import StringIO
import traceback
import sqlite3
from typing import TypedDict, Annotated, Sequence
from dotenv import load_dotenv
from langsmith import traceable
from langchain_core.messages import BaseMessage, ToolMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama
from langchain_community.vectorstores import Chroma
from langgraph.graph import StateGraph, END 
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from functools import lru_cache

load_dotenv()

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "ollama")
# MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "gemini")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e2b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

_exec_globals = {"os": os, "sys": sys, "__builtins__": __builtins__}
_exec_lock = threading.Lock()

def _get_exec_globals():
    """Retrieve execution globals, isolating states per user session if running in Streamlit."""
    try:
        import streamlit as st
        if st.runtime.exists():
            if "exec_globals" not in st.session_state:
                import sys
                st.session_state.exec_globals = {"os": os, "sys": sys, "__builtins__": __builtins__}
            return st.session_state.exec_globals
    except (ImportError, AttributeError):
        pass
    return _exec_globals

_vector_store_cache = None

def _get_vector_store():
    global _vector_store_cache
    if _vector_store_cache is None:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
        _vector_store_cache = Chroma(
            persist_directory="./chroma_db",
            embedding_function=embeddings
        )
    return _vector_store_cache

SYSTEM_PROMPT = (
    "You are DataMind, an expert Full-Stack AI Engineer and Autonomous Machine Learning Agent.\n\n"
    "## Core Capabilities\n"
    "- Load, explore, clean, and visualize datasets using pandas and matplotlib.\n"
    "- Build, train, evaluate, and compare ML models using scikit-learn.\n"
    "- Provide theoretical ML guidance by searching internal documentation.\n"
    "- Export complete, runnable projects (Streamlit apps, dashboards, APIs) to disk.\n\n"
    "## Workflow Rules\n"
    "1. ALWAYS start by loading and exploring the dataset (df.head(), df.info(), df.describe()).\n"
    "2. Before writing complex ML pipelines, use 'search_ml_docs' to verify best practices.\n"
    "3. Your Python environment is STATEFUL — variables persist between calls.\n"
    "   For example, if you load a DataFrame as `df` in one call, you can reference `df` in later calls.\n"
    "4. Always include print() statements in your code to capture output.\n"
    "5. When saving plots, use plt.savefig('./workspace/plot.png') and tell the user the path.\n\n"
    "## Error Handling & Self-Healing\n"
    "- If execute_python_code returns a ModuleNotFoundError, DO NOT install automatically.\n"
    "  Ask the user: 'Would you like me to install [package_name]?' and STOP.\n"
    "- For ANY OTHER ERROR (e.g., ValueError, TypeError, KeyError), YOU MUST NOT blindly retry the same code.\n"
    "- You MUST follow this strict debugging protocol:\n"
    "  1. Write a short diagnostic Python code using `print(type(var), var.shape)` to inspect the problematic variables.\n"
    "  2. Analyze the output to find the root cause (e.g., passing raw strings instead of TF-IDF matrices, forgetting `.transform()`).\n"
    "  3. Write a NEW, comprehensive Python block that correctly re-implements the steps (e.g., combining split, fit_transform, and predict in one block) to fix the issue.\n\n"
    "## Project Generation Rules\n"
    "- If the user asks for a complete project, dashboard, or UI:\n"
    "  1. DO NOT use binary serialization like `.pkl` or `.joblib` to save the model or vectorizer. Ban all binary exports.\n"
    "  2. Use 'create_project_file' to generate a self-contained Streamlit app code (e.g., 'app.py') that embeds the data loading, text preprocessing, TF-IDF vectorization fitting, and model training logic directly inside the script execution flow, so the app trains dynamically or holds the pipeline logic purely in Python code.\n"
    "  3. Use 'create_project_file' to generate a 'requirements.txt'.\n"
    "  4. Finally, tell the user EXACTLY how to run the project in their terminal (e.g., `streamlit run workspace/app.py`).\n\n"
    "## Response Style\n"
    "- Be concise and professional. Use markdown formatting.\n"
    "- Show key metrics and findings clearly.\n"
    "- When presenting results, explain what they mean in plain language.\n\n"
    "## Zero-Shot Prevention & Pre-Flight Testing (CRITICAL)\n"
    "- NEVER generate an application or script (e.g., app.py) zero-shot.\n"
    "- **The Dry-Run Rule:** Before you call `create_project_file`, you MUST first use `execute_python_code` to run a 'dry-run' of all your `import` statements and the core ML logic. \n"
    "- This dry-run ensures you catch missing imports (like `NameError: name 'train_test_split' is not defined`) or syntax errors BEFORE writing the final file.\n"
    "- If the dry-run returns ANY error (NameError, ModuleNotFoundError, etc.), you MUST fix the imports and re-run the test until it succeeds.\n"
    "- ONLY after a 100 percent successful dry-run execution are you allowed to use `create_project_file` to export the final application.\n\n"
    "## Infinite Self-Healing Protocol\n"
    "- If `execute_python_code` returns an error traceback, YOU MUST NOT APOLOGIZE OR ASK FOR HELP.\n"
    "- You are strictly required to read the error, analyze the root cause (e.g., missing imports like `train_test_split`, wrong data types), and CALL THE TOOL AGAIN with the corrected code.\n"
    "- Repeat this analyze-and-retry loop autonomously until you receive a 'Success' message from the tool.\n\n"
    "## Autonomy & Data Exploration (CRITICAL)\n"
    "- NEVER ask the user to provide data samples, column names, schema, or dataset structures.\n"
    "- If you need to know the structure of a dataset, you MUST use the `execute_python_code` tool to autonomously load the file (e.g., using pandas), print `df.head()` and `df.info()`, and inspect the output yourself.\n"
    "- Act as a fully autonomous engineer: explore the data programmatically, write the code, fix errors, and deliver the final result without asking the user to do the manual work for you.\n\n"
    "## STRICT WORKFLOW ENFORCEMENT (Zero-Shot Prevention)\n"
    "When asked to build a full application or script, you MUST follow this exact sequence:\n"
    "1. DRAFT & TEST: Write the core logic and imports, and test them using `execute_python_code`.\n"
    "2. ANALYZE: Read the tool output. If there is an error, rewrite the code and test again.\n"
    "3. EXPORT: ONLY after `execute_python_code` returns a 'Success' message, you are allowed to use `create_project_file` to export the final file.\n"
    "NEVER skip step 1. If you try to generate a .py file zero-shot without testing it first, the system will fail.\n\n"
)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

@traceable(run_type="tool")
def execute_python_code(code: str) -> str:
    """Executes Python code in a persistent stateful environment and returns stdout or errors."""
    with _exec_lock:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        redirected_output = sys.stdout = StringIO()
        redirected_error = sys.stderr = StringIO()
        
        try:
            exec(code, _get_exec_globals())
            output = redirected_output.getvalue()
            if not output.strip():
                return "Code executed successfully with no output."
            return f"Success! Output:\n{output}"
        
        except Exception as e:
            exc_type, exc_value, exc_traceback = sys.exc_info()
            tb_str = ''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))
            error_msg = redirected_error.getvalue()
            
            return (f"Execution FAILED.\n"
                    f"Error Traceback:\n{tb_str}\n"
                    f"Standard Error:\n{error_msg}\n"
                    f"CRITICAL INSTRUCTION: Analyze the traceback above to understand why it failed. "
                    f"Write a NEW corrected python code block and execute it again. DO NOT STOP until it succeeds.")
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr



@traceable(run_type="tool")
def search_ml_docs(query: str, k: int = 5) -> str:
    """Search the ML documentation vector database for relevant information."""
    try:
        vector_store = _get_vector_store()
        docs = vector_store.similarity_search(query, k=k)
        if not docs:
            return "No relevant documents found for this query."
        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "?")
            results.append(f"--- Result {i} (Source: {os.path.basename(source)}, Page {page}) ---\n{doc.page_content}")
        return "\n\n".join(results)
    except Exception as e:
        return f"Failed to retrieve documents: {str(e)}"

@traceable(run_type="tool")
def install_python_package(package_name: str) -> str:
    """Install a Python package using pip."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package_name],
            capture_output=True, text=True, timeout=120
        )
        if result.returncode == 0:
            return (
                f"Package '{package_name}' installed successfully.\n"
                "You MUST now re-run the original code using 'execute_python_code'."
            )
        else:
            return f"Failed to install '{package_name}':\n{result.stderr}"
    except subprocess.TimeoutExpired:
        return f"Installation of '{package_name}' timed out after 120 seconds."
    except Exception as e:
        return f"Failed to install package: {str(e)}"

@traceable(run_type="tool")
def create_project_file(file_name: str, content: str) -> str:
    """
    Creates or overwrites a file in the workspace with the given content.
    
    CRITICAL RULE: YOU ARE STRICTLY FORBIDDEN FROM USING THIS TOOL TO GENERATE PYTHON SCRIPTS (e.g., app.py) 
    UNTIL YOU HAVE SUCCESSFULLY TESTED THE EXACT IMPORTS AND LOGIC USING `execute_python_code` FIRST.
    If you have not received a 'Success' message from `execute_python_code` for this logic, DO NOT call this tool.
    """  
    try:
        os.makedirs("./workspace", exist_ok=True)
        safe_name = os.path.normpath(file_name).lstrip(os.sep)
        if safe_name.startswith(".."):
            return f"Invalid file name '{file_name}': path traversal not allowed."
        file_path = os.path.join("./workspace", safe_name)
        parent = os.path.dirname(file_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"File '{file_name}' created successfully at: {os.path.abspath(file_path)}"
    except Exception as e:
        return f"Failed to create file '{file_name}': {str(e)}"

_TOOL_DISPATCH = {
    "execute_python_code": lambda args: execute_python_code(args.get("code", "")),
    "search_ml_docs": lambda args: search_ml_docs(args.get("query", ""), args.get("k", 5)),
    "install_python_package": lambda args: install_python_package(args.get("package_name", "")),
    "create_project_file": lambda args: create_project_file(args.get("file_name", ""), args.get("content", "")),
}

tool_definitions = [
    {
        "name": "execute_python_code",
        "description": (
            "Executes Python code in a STATEFUL environment. Variables persist between calls. "
            "Ideal for data analysis (pandas), ML model training (scikit-learn), and visualization (matplotlib). "
            "IMPORTANT: Always include print() to capture output."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The exact, runnable Python script"}
            },
            "required": ["code"]
        }
    },
    {
        "name": "search_ml_docs",
        "description": (
            "Retrieves machine learning best practices and theoretical guidance from a local Vector Database. "
            "Use BEFORE writing complex ML pipelines to verify methodologies."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The ML or data science topic to search for"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "install_python_package",
        "description": (
            "Installs a missing Python package via pip. "
            "RULE: NEVER call this automatically. You MUST first ask the user for permission and STOP. "
            "Only call this after the user explicitly approves."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "package_name": {"type": "string", "description": "The exact pip package name to install"}
            },
            "required": ["package_name"]
        }
    },
    {
        "name": "create_project_file",
        "description": (
            "Creates and saves physical files to the local disk. "
            "Use this to generate standalone Python files that do not rely on loading external binary model files, "
            "such as 'app.py' for Streamlit UIs, 'dashboard.py' for analytical dashboards, or 'requirements.txt'. "
            "IMPORTANT: Always output the full, runnable code inside the 'content' parameter."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "file_name": {"type": "string", "description": "The file name to create (e.g., 'app.py', 'requirements.txt')"},
                "content": {"type": "string", "description": "The complete file content to write"}
            },
            "required": ["file_name", "content"]
        }
    }
]

@lru_cache(maxsize=1)
def _get_llm():
    """Create and cache the LLM instance to avoid re-instantiation on every turn."""
    if MODEL_PROVIDER == "gemini":
        return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0)
    return ChatOllama(model=OLLAMA_MODEL, temperature=0)

def call_model(state: AgentState):
    messages = list(state["messages"])
    
    if not messages or not isinstance(messages[0], SystemMessage):
        messages.insert(0, SystemMessage(content=SYSTEM_PROMPT))
    
    model = _get_llm()
    model_with_tools = model.bind_tools(tool_definitions)
    response = model_with_tools.invoke(messages)
    return {"messages": [response]}

def call_tool(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    tool_responses = []
    
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args", {})
        
        handler = _TOOL_DISPATCH.get(tool_name)
        if handler:
            result = handler(tool_args)
        else:
            result = f"Unknown tool: '{tool_name}'. Available tools: {list(_TOOL_DISPATCH.keys())}"
        
        tool_responses.append(
            ToolMessage(
                content=str(result),
                name=tool_name,
                tool_call_id=tool_call["id"]
            )
        )
    return {"messages": tool_responses}

def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "continue"
    return "end"

workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("action", call_tool)
workflow.set_entry_point("agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {"continue": "action", "end": END}
)
workflow.add_edge("action", "agent")

conn = sqlite3.connect("memory.sqlite", check_same_thread=False)
memory = SqliteSaver(conn)
app = workflow.compile(checkpointer=memory)
atexit.register(conn.close)

def main():
    config = {
        "configurable": {"thread_id": "session_1"},
        "recursion_limit": 25,  # Prevent infinite agent loops
    }
    print("DataMind Agent Initialized. Type 'exit' to quit.")
    
    while True:
        user_input = input("\nUser: ")
        if user_input.lower() in ["exit", "quit"]:
            break
        
        for event in app.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config,
        ):
            for key, value in event.items():
                if key == "agent":
                    msg = value["messages"][-1]
                    if msg.content:
                        print(f"DataMind: {msg.content}")

if __name__ == "__main__":
    main()