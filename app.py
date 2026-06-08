import streamlit as st
from dotenv import load_dotenv
from rag.loader import load_and_split_pdf
from rag.embedder import build_vectorstore, get_retriever, make_collection_name
from rag.chain import build_rag_chain, ask

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    .main-title { font-size: 2.2rem; font-weight: 700; color: #4fc3f7; }
    .subtitle { color: #90a4ae; font-size: 1rem; margin-bottom: 2rem; }
    .source-badge {
        display: inline-block;
        background: #1e3a5f;
        color: #4fc3f7;
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 0.75rem;
        margin-right: 4px;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] span {
        color: #ffffff !important;
        font-size: 1rem !important;
        line-height: 1.6 !important;
    }
    [data-testid="stChatMessage"][data-testid="stChatMessage"] {
        border-radius: 12px !important;
        padding: 12px !important;
        margin-bottom: 8px !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background-color: #1a3a5c !important;
        margin-left: 15% !important;
        margin-right: 0 !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
        background-color: #1e2530 !important;
        margin-right: 15% !important;
        margin-left: 0 !important;
    }
    [data-testid="stSidebar"] {
        background-color: #161b22 !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        color: #c9d1d9 !important;
    }
    .stChatInputContainer textarea {
        background-color: #1e2530 !important;
        color: #ffffff !important;
        border: 1px solid #30363d !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🔬 AI Research Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a PDF and ask questions about its content — powered by Groq + RAG</div>', unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# ── Sidebar: PDF Upload ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file:
        if uploaded_file.name != st.session_state.current_file:
            with st.spinner("⚙️ Processing PDF..."):
                try:
                    # 1. Load & chunk
                    chunks = load_and_split_pdf(uploaded_file)
                    st.info(f"📑 Split into **{len(chunks)} chunks**")

                    # 2. Embed & store
                    collection = make_collection_name(uploaded_file.name)
                    vectorstore = build_vectorstore(chunks, collection_name=collection)

                    # 3. Build RAG chain
                    retriever = get_retriever(vectorstore)
                    chain, _ = build_rag_chain(retriever)

                    # Save to session
                    st.session_state.rag_chain = chain
                    st.session_state.current_file = uploaded_file.name
                    st.session_state.messages = []  # Reset chat

                    st.success(f"✅ Ready! Ask me anything about **{uploaded_file.name}**")
                except Exception as e:
                    st.error(f"Error processing PDF: {e}")
        else:
            st.success(f"✅ **{uploaded_file.name}** loaded")

    st.divider()
    st.markdown("**How it works:**")
    st.markdown("1. Upload a PDF\n2. It gets chunked & embedded\n3. Your question retrieves relevant chunks\n4. Groq LLM answers from those chunks")

    if st.session_state.current_file:
        if st.button("🗑️ Clear chat"):
            st.session_state.messages = []
            st.rerun()

# ── Chat interface ────────────────────────────────────────────────────────────
if not st.session_state.rag_chain:
    st.info("👈 Upload a PDF from the sidebar to get started.")
else:
    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                pages = " ".join(
                    f'<span class="source-badge">Page {p+1}</span>'
                    for p in msg["sources"]
                )
                st.markdown(f"**Sources:** {pages}", unsafe_allow_html=True)

    # Chat input
    if prompt := st.chat_input("Ask a question about the document..."):
        # Show user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = ask(st.session_state.rag_chain, prompt)
                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    if sources:
                        pages = " ".join(
                            f'<span class="source-badge">Page {p+1}</span>'
                            for p in sources
                        )
                        st.markdown(f"**Sources:** {pages}", unsafe_allow_html=True)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                except Exception as e:
                    err = f"⚠️ Error: {e}"
                    st.error(err)
                    st.session_state.messages.append({"role": "assistant", "content": err})