import streamlit as st
import os
from bs4 import BeautifulSoup
from langchain_community.document_loaders.recursive_url_loader import RecursiveUrlLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import ChatCohere, CohereEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.tools import tool
from langgraph.graph import StateGraph, START
from typing import Annotated
from langchain_core.messages import HumanMessage, BaseMessage, AIMessage
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages
from typing import TypedDict
from langgraph.checkpoint.memory import InMemorySaver

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CityFurnish Assistant",
    page_icon="🛋️",
    layout="centered"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
h1 {
    font-family: 'DM Serif Display', serif;
}
.stChatMessage {
    border-radius: 12px;
}
.stSpinner > div {
    border-top-color: #c17f5a !important;
}
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────
st.title("🛋️ CityFurnish Assistant")
st.caption("Ask me anything about CityFurnish — products, brands, prices, and more.")
st.divider()

# ─── API Key ─────────────────────────────────────────────────────────────────
COHERE_API_KEY = st.sidebar.text_input(
    "🔑 Cohere API Key",
    type="password",
    value=os.environ.get("COHERE_API_KEY", ""),
    help="Enter your Cohere API key. Get one free at cohere.com"
)

if not COHERE_API_KEY:
    st.sidebar.warning("Please enter your Cohere API key to start.")
    st.info("👈 Enter your **Cohere API Key** in the sidebar to get started.")
    st.stop()

os.environ["COHERE_API_KEY"] = COHERE_API_KEY

# ─── Load & Build RAG (cached so it only runs once) ──────────────────────────
@st.cache_resource(show_spinner=False)
def build_chatbot(_api_key: str):
    """Load website, build vector store, and compile the LangGraph agent."""

    def extract_text(html: str) -> str:
        if not html or not html.strip().startswith("<"):
            return ""
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return "\n".join(
            tag.get_text(" ", strip=True)
            for tag in soup.find_all(["h1", "h2", "h3", "p", "li"])
        )

    # Load website content
    loader = RecursiveUrlLoader(
        url="https://cityfurnish.com/",
        max_depth=2,
        extractor=extract_text
    )
    docs = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    # Build FAISS vector store
    embeddings = CohereEmbeddings(model="embed-english-v3.0")
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
    retriever = vectorstore.as_retriever()

    # RAG Tool
    @tool
    def rag_tool(query: str) -> str:
        """Search the CityFurnish website content to answer user questions."""
        results = retriever.invoke(query)
        if not results:
            return "No relevant information found on the website."
        return "\n\n".join([doc.page_content for doc in results])

    # LLM + Tool binding
    llm = ChatCohere()
    tools = [rag_tool]
    llm_with_tool = llm.bind_tools(tools)

    # LangGraph State
    class ChatState(TypedDict):
        messages: Annotated[list[BaseMessage], add_messages]

    def chat_node(state: ChatState):
        response = llm_with_tool.invoke(state["messages"])
        return {"messages": response}

    # Build Graph
    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    checkpointer = InMemorySaver()
    chatbot = graph.compile(checkpointer=checkpointer)
    return chatbot


# ─── Init chatbot with loading message ───────────────────────────────────────
with st.spinner("🔄 Loading CityFurnish website data... This takes ~30 seconds on first run."):
    chatbot = build_chatbot(COHERE_API_KEY)

# ─── Session State ───────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.thread_id = "streamlit-session-1"

# ─── Display Chat History ────────────────────────────────────────────────────
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

# ─── Suggested Questions (only shown when chat is empty) ─────────────────────
if not st.session_state.messages:
    st.markdown("**💡 Try asking:**")
    col1, col2 = st.columns(2)
    suggestions = [
        "What products does CityFurnish offer?",
        "What are the available furniture brands?",
        "How does the rental process work?",
        "What are the pricing plans?",
    ]
    for i, suggestion in enumerate(suggestions):
        col = col1 if i % 2 == 0 else col2
        if col.button(suggestion, use_container_width=True):
            st.session_state.pending_question = suggestion
            st.rerun()

# ─── Handle suggested question click ─────────────────────────────────────────
if "pending_question" in st.session_state:
    prompt = st.session_state.pop("pending_question")
else:
    prompt = st.chat_input("Ask about CityFurnish products, prices, brands...")

# ─── Process Input ───────────────────────────────────────────────────────────
if prompt:
    human_msg = HumanMessage(content=prompt)
    st.session_state.messages.append(human_msg)

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            result = chatbot.invoke(
                {"messages": [human_msg]},
                config=config
            )
            response_text = result["messages"][-1].content

        st.write(response_text)
        st.session_state.messages.append(AIMessage(content=response_text))

# ─── Sidebar Info ────────────────────────────────────────────────────────────
st.sidebar.divider()
st.sidebar.markdown("### About")
st.sidebar.info(
    "This chatbot uses **RAG** (Retrieval-Augmented Generation) "
    "to answer questions by searching the CityFurnish website in real time."
)

if st.sidebar.button("🗑️ Clear Chat", use_container_width=True):
    st.session_state.messages = []
    st.session_state.thread_id = f"session-{len(st.session_state.get('messages', []))}"
    st.rerun()
