"""Streamlit front-end for the RAG Document Q&A Assistant.

Run with:
    streamlit run app.py
"""
import streamlit as st

from src import config
from src.ingest import run_ingestion
from src.rag_graph import RAGPipeline

st.set_page_config(page_title="Document Q&A Assistant", page_icon="📄")

st.title("📄 Document Q&A Assistant")
st.caption("Retrieval-Augmented Generation with a self-correcting LangGraph pipeline")

with st.sidebar:
    st.header("Setup")
    st.write(f"**LLM provider:** `{config.LLM_PROVIDER}`")
    st.write("Change this in your `.env` file (`openai`, `anthropic`, or `local`).")
    st.divider()
    st.write("Drop `.pdf` / `.txt` / `.docx` files into `sample_data/`, then:")
    if st.button("Rebuild index from sample_data/"):
        with st.spinner("Loading, chunking, and embedding documents..."):
            run_ingestion()
        st.success("Index rebuilt.")
        st.cache_resource.clear()


@st.cache_resource(show_spinner="Loading RAG pipeline...")
def load_pipeline():
    return RAGPipeline()


if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.write(turn["content"])

question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    try:
        pipeline = load_pipeline()
    except Exception as e:
        st.error(
            f"Couldn't load the pipeline: {e}\n\n"
            "Run `python -m src.ingest` first to build the FAISS index."
        )
        st.stop()

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and reasoning..."):
            result = pipeline.ask(question)
        st.write(result["answer"])
        if result["sources"]:
            st.caption(f"Sources: {', '.join(result['sources'])}")
        if result["rewrites_used"]:
            st.caption(
                f"Query was rewritten {result['rewrites_used']} time(s) to improve retrieval."
            )
    st.session_state.history.append({"role": "assistant", "content": result["answer"]})
