import os
import uuid
import json
import streamlit as st
import threading
from langchain_core.messages import HumanMessage
from main_agent import app

st.set_page_config(
    page_title="DataMind AI — Autonomous ML Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    .stApp { font-family: 'Inter', sans-serif; }
    .app-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2rem 2.5rem; border-radius: 16px; margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.06);
    }
    .app-header h1 {
        margin: 0; font-size: 2rem; font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .app-header p { margin: 0.3rem 0 0 0; color: #94a3b8; font-size: 0.95rem; }
    section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%); }
    .stChatMessage[data-testid="stChatMessage"] { border-radius: 12px; border: 1px solid rgba(255,255,255,0.04); margin-bottom: 0.5rem; }
    .tool-output {
        background: rgba(15, 23, 42, 0.6); border-left: 3px solid #818cf8;
        border-radius: 8px; padding: 1rem; margin: 0.5rem 0; font-size: 0.88rem;
    }
    .tool-output .tool-label { color: #a78bfa; font-weight: 600; font-size: 0.78rem; text-transform: uppercase; margin-bottom: 0.5rem; }
    .history-btn { width: 100%; text-align: left; padding: 0.5rem; background: transparent; border: none; color: #e2e8f0; cursor: pointer; border-radius: 4px; }
    .history-btn:hover { background: rgba(255,255,255,0.1); }
</style>
""", unsafe_allow_html=True)

WORKSPACE_DIR = "./workspace"
HISTORY_DIR = os.path.join(WORKSPACE_DIR, "history")
REGISTRY_FILE = os.path.join(HISTORY_DIR, "sessions_registry.json")
os.makedirs(HISTORY_DIR, exist_ok=True)

_registry_lock = threading.Lock()

def load_registry():
    with _registry_lock:
        if os.path.exists(REGISTRY_FILE):
            try:
                with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {}

def save_registry(registry):
    with _registry_lock:
        try:
            with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
                json.dump(registry, f, ensure_ascii=False, indent=4)
        except IOError:
            pass

def save_ui_messages(thread_id, messages):
    file_path = os.path.join(HISTORY_DIR, f"{thread_id}.json")
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(messages, f, ensure_ascii=False, indent=4)
    except IOError:
        pass

def load_ui_messages(thread_id):
    file_path = os.path.join(HISTORY_DIR, f"{thread_id}.json")
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return []

def generate_session_title(prompt: str) -> str:
    from main_agent import _get_llm
    try:
        llm = _get_llm()
        res = llm.invoke([HumanMessage(content=f"Generate a very short title (max 4 words) for this user prompt. Do not use quotes or markdown. Prompt: {prompt}")])
        return res.content.strip().replace('"', '')
    except Exception:
        return prompt[:20] + "..."

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_file_path" not in st.session_state:
    st.session_state.uploaded_file_path = None
if "is_processing" not in st.session_state:
    st.session_state.is_processing = False

registry = load_registry()

with st.sidebar:
    st.markdown("### 🧠 DataMind")
    
    if st.button("➕ New Chat", use_container_width=True, type="primary", disabled=st.session_state.is_processing):
        if "exec_globals" in st.session_state:
            del st.session_state.exec_globals
        st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.uploaded_file_path = None
        st.session_state.is_processing = False
        st.rerun()

    st.markdown("### 📂 Data Upload")
    uploaded_file = st.file_uploader("Drop your dataset here", type=["csv", "xlsx", "json", "parquet"], label_visibility="collapsed", disabled=st.session_state.is_processing)
    if uploaded_file:
        session_workspace = os.path.join(WORKSPACE_DIR, st.session_state.thread_id)
        os.makedirs(session_workspace, exist_ok=True)
        file_path = os.path.join(session_workspace, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.session_state.uploaded_file_path = file_path
        st.success(f"Loaded: {uploaded_file.name}")

    st.markdown("---")
    st.markdown("### 💬 Chat History")
    
    for t_id, title in reversed(list(registry.items())):
        col1, col2 = st.columns([0.82, 0.18])
        with col1:
            if st.button(f"💬 {title}", key=f"btn_{t_id}", use_container_width=True, disabled=st.session_state.is_processing):
                if "exec_globals" in st.session_state:
                    del st.session_state.exec_globals
                st.session_state.thread_id = t_id
                st.session_state.messages = load_ui_messages(t_id)
                st.session_state.uploaded_file_path = None
                st.rerun()
        with col2:
            if st.button("❌", key=f"del_{t_id}", use_container_width=True, help="Delete this chat", disabled=st.session_state.is_processing):
                del registry[t_id]
                save_registry(registry)
                file_to_delete = os.path.join(HISTORY_DIR, f"{t_id}.json")
                if os.path.exists(file_to_delete):
                    os.remove(file_to_delete)
                if st.session_state.thread_id == t_id:
                    if "exec_globals" in st.session_state:
                        del st.session_state.exec_globals
                    st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
                    st.session_state.messages = []
                    st.session_state.uploaded_file_path = None
                st.rerun()

st.markdown("""
<div class="app-header">
    <h1>🧠 DataMind AI</h1>
    <p>Autonomous Machine Learning & Data Science Agent</p>
</div>
""", unsafe_allow_html=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🧠"):
        st.markdown(msg["content"], unsafe_allow_html=True)

prompt = st.chat_input("Ask DataMind to analyze data or build models...", disabled=st.session_state.is_processing)

if prompt:
    st.session_state.is_processing = True
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()

if st.session_state.is_processing and st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    latest_user_prompt = st.session_state.messages[-1]["content"]
    
    is_first_turn = (st.session_state.thread_id not in registry)
    if is_first_turn:
        new_title = generate_session_title(latest_user_prompt)
        registry[st.session_state.thread_id] = new_title
        save_registry(registry)
    
    if st.session_state.uploaded_file_path:
        final_prompt = f"The active dataset is located at '{st.session_state.uploaded_file_path}'. Please use it to answer the following user request:\n\n{latest_user_prompt}"
    else:
        final_prompt = latest_user_prompt
        
    with st.chat_message("assistant", avatar="🧠"):
        response_container = st.empty()
        full_response = ""
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        initial_state = {"messages": [HumanMessage(content=final_prompt)]}
        
        with st.spinner("🧠 DataMind is thinking..."):
            try:
                for event in app.stream(initial_state, config):
                    for key, value in event.items():
                        if key == "agent":
                            agent_msg = value["messages"][-1]
                            if agent_msg.content:
                                full_response += f"{agent_msg.content}\n\n"
                        elif key == "action":
                            for tm in value["messages"]:
                                tool_label = tm.name.replace("_", " ").title()
                                import html
                                escaped_content = html.escape(tm.content)
                                full_response += (
                                    f'<div class="tool-output">'
                                    f'<div class="tool-label">⚙️ {tool_label}</div>'
                                    f'<pre style="white-space: pre-wrap; word-wrap: break-word; background: transparent; border: none; padding: 0; margin: 0; font-family: monospace; color: #e2e8f0;">{escaped_content}</pre>'
                                    f'</div>\n\n'
                                )
                        response_container.markdown(full_response, unsafe_allow_html=True)
            except Exception as e:
                import traceback
                traceback.print_exc()
                full_response = f"⚠️ **Error:** {str(e)}"
                response_container.markdown(full_response)
        
        if not full_response.strip():
            full_response = "✅ Task completed successfully."
            response_container.markdown(full_response)
            
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        save_ui_messages(st.session_state.thread_id, st.session_state.messages)
        st.session_state.is_processing = False
        st.rerun()