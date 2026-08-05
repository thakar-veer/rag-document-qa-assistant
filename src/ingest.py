"""Document ingestion: load raw files, split into chunks, and build a
FAISS vector store that the RAG pipeline can query.

Run directly to (re)build the index:

    python -m src.ingest
"""
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from . import config

LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".docx": Docx2txtLoader,
}


def load_documents(data_dir: Path = config.DATA_DIR) -> List[Document]:
    """Load every supported file in `data_dir` into LangChain Documents."""
    docs: List[Document] = []
    for path in sorted(Path(data_dir).glob("**/*")):
        if not path.is_file():
            continue
        loader_cls = LOADER_MAP.get(path.suffix.lower())
        if loader_cls is None:
            continue
        loaded = loader_cls(str(path)).load()
        for d in loaded:
            d.metadata["source"] = path.name
        docs.extend(loaded)

    if not docs:
        raise FileNotFoundError(
            f"No supported documents (.pdf, .txt, .docx) found in {data_dir}"
        )
    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks sized for embedding + retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vectorstore(chunks: List[Document]) -> FAISS:
    """Embed chunks and persist a FAISS index to disk."""
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(str(config.INDEX_DIR))
    return store


def run_ingestion() -> FAISS:
    """End-to-end ingest: load -> chunk -> embed -> persist. Returns the store."""
    docs = load_documents()
    chunks = chunk_documents(docs)
    print(f"Loaded {len(docs)} document(s) -> split into {len(chunks)} chunk(s).")
    store = build_vectorstore(chunks)
    print(f"FAISS index saved to {config.INDEX_DIR}")
    return store


if __name__ == "__main__":
    run_ingestion()
