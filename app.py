import streamlit as st
import json
import os
from datetime import datetime
from retriever import Retriever
from llm import LLMEngine

# -- Page config
st.set_page_config(
    page_title="RotaBot",
    page_icon="⚙️",
    layout="centered"
)

# -- Custom styling
st.markdown("""
    <style>
        .main { background-color: #0f1117; }
        .stChatMessage { border-radius: 10px; margin-bottom: 10px; }
        .source-box {
            background-color: #1e2130;
            border-left: 3px solid #4a9eff;
            padding: 8px 12px;
            border-radius: 4px;
            font-size: 0.8em;
            color: #a0aec0;
            margin-top: 8px;
        }
    </style>
""", unsafe_allow_html=True)

# -- Chat history log
LOG_DIR = "chat_logs"
os.makedirs(LOG_DIR, exist_ok=True)

def save_to_log(equipment, role, content, sources):
    log_file = os.path.join(LOG_DIR, f"{datetime.now().strftime('%Y-%m-%d')}.json")
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "equipment_filter": equipment,
        "role": role,
        "content": content,
        "sources": sources
    }
    if os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8") as f:
            log = json.load(f)
    else:
        log = []
    log.append(entry)
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

# -- Header
st.markdown("# RotaBot")
st.markdown("**Rotating Equipment Field Assistant** - Pumps - Compressors - Turbines")
st.divider()

# -- Load models
@st.cache_resource
def load_engines():
    retriever = Retriever()
    llm = LLMEngine()
    return retriever, llm

with st.spinner("Loading RotaBot knowledge base..."):
    retriever, llm = load_engines()

# -- Sidebar
with st.sidebar:
    st.markdown("## Equipment Filter")
    st.markdown("Select the equipment you are working on:")

    equipment = st.radio(
        label="Equipment type",
        options=["All Equipment", "Pumps", "Compressors", "Turbines"],
        index=0,
        label_visibility="collapsed"
    )

    equipment_map = {
        "All Equipment": "all",
        "Pumps": "pump",
        "Compressors": "compressor",
        "Turbines": "turbine"
    }
    equipment_filter = equipment_map[equipment]

    st.divider()

    # -- Chat log viewer
    st.markdown("## Chat Logs")
    log_files = sorted(
        [f for f in os.listdir(LOG_DIR) if f.endswith(".json")],
        reverse=True
    )

    if log_files:
        selected_log = st.selectbox("View past session:", log_files)
        if st.button("Load Log"):
            log_path = os.path.join(LOG_DIR, selected_log)
            with open(log_path, "r", encoding="utf-8") as f:
                log_data = json.load(f)
            st.markdown(f"**{selected_log}** - {len(log_data)} messages")
            for entry in log_data:
                role_icon = "Engineer" if entry["role"] == "user" else "RotaBot"
                st.markdown(
                    f"**{role_icon} [{entry['timestamp']}]** "
                    f"*[{entry['equipment_filter']}]*\n\n{entry['content']}"
                )
                if entry.get("sources"):
                    st.caption(f"Sources: {', '.join(entry['sources'])}")
                st.divider()
    else:
        st.caption("No logs yet. Start chatting!")

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# -- Equipment banner
equipment_descriptions = {
    "all": ("All Equipment", "Searching across all rotating equipment documents."),
    "pump": ("Pumps", "Focused on pump-related documents and knowledge."),
    "compressor": ("Compressors", "Focused on compressor-related documents and knowledge."),
    "turbine": ("Turbines", "Focused on turbine-related documents and knowledge.")
}

banner_title, banner_desc = equipment_descriptions[equipment_filter]
st.info(f"**{banner_title}** - {banner_desc}")

# -- Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    welcome = f"Hello! I am RotaBot, your rotating equipment assistant. You have selected **{equipment}**. Ask me anything and I will answer based on your technical documents."
    st.session_state.messages.append({
        "role": "assistant",
        "content": welcome,
        "sources": []
    })

# -- Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            sources_text = " - ".join(message["sources"])
            st.markdown(
                f'<div class="source-box">Sources: {sources_text}</div>',
                unsafe_allow_html=True
            )

# -- Chat input
if prompt := st.chat_input("Ask about your selected equipment..."):

    save_to_log(equipment_filter, "user", prompt, [])

    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "sources": []
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    if equipment_filter != "all":
        enhanced_query = f"{equipment_filter} - {prompt}"
    else:
        enhanced_query = prompt

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            results = retriever.retrieve(enhanced_query)
            context, sources = retriever.format_context(results)
            response = llm.generate_answer(enhanced_query, context, sources)
            answer = response["answer"]
            sources = response["sources"]

        st.markdown(answer)

        if sources:
            sources_text = " - ".join(sources)
            st.markdown(
                f'<div class="source-box">Sources: {sources_text}</div>',
                unsafe_allow_html=True
            )

    save_to_log(equipment_filter, "assistant", answer, sources)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })