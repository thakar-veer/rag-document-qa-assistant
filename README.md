# Document Q&A Assistant — Corrective RAG with LangGraph

A Retrieval-Augmented Generation (RAG) system that answers questions about your
own documents (PDF / DOCX / TXT), with a twist: instead of a single fixed
retrieve-then-generate chain, it uses **LangGraph** to build a small
self-correcting agent that grades its own retrieved documents, rewrites the
query if retrieval comes back weak, and only then generates an answer.

Ask it a question, and it tells you which document(s) it used to answer.

## Why this project exists

Most beginner RAG demos are a single straight-line chain:
`embed query -> similarity search -> stuff into prompt -> generate`.
That's fine until the retriever pulls back irrelevant chunks — then the LLM
either hallucinates or gives a low-quality answer with no way to recover.

This project implements a simplified version of **Corrective RAG (CRAG)**:

```
                 ┌─────────────┐
        ┌───────▶│  retrieve   │◀────────────┐
        │        └──────┬──────┘             │
        │               ▼                    │
        │        ┌──────────────┐            │
        │        │ grade_docs   │            │
        │        └──────┬───────┘            │
        │               │                    │
        │      documents relevant?           │
        │        │             │             │
        │       yes            no            │
        │        │             │             │
        │        ▼             ▼             │
        │   ┌─────────┐   retries left? ─────┘
        │   │ generate│        │
        │   └────┬────┘        no
        │        ▼             │
        │       END       generate (flag: low confidence)
        │                      │
        └──────────────────────┘
              (rewrite_query)
```

- **retrieve** — semantic search over a FAISS vector index
- **grade_documents** — the LLM checks each retrieved chunk for actual
  relevance to the question and discards the rest
- **rewrite_query** — if nothing relevant came back, the LLM rewrites the
  question to be more specific and retries retrieval (bounded, so it can't
  loop forever)
- **generate** — answers strictly from the surviving context, and says
  "I don't know" rather than making something up if the context is empty

## Tech stack

| Layer            | Choice                                              |
|------------------|------------------------------------------------------|
| Orchestration    | LangGraph (`StateGraph`)                             |
| Retrieval chain  | LangChain (loaders, splitters, retrieval)             |
| Vector store     | FAISS (local, no external DB needed)                  |
| Embeddings       | `sentence-transformers/all-MiniLM-L6-v2` (free, local)|
| LLM              | Pluggable: OpenAI, Anthropic, or a local HF model      |
| UI               | Streamlit chat interface                              |

The LLM is swappable via one environment variable (`LLM_PROVIDER`), so the
project runs completely free and offline (`local`) or with a hosted model
(`openai` / `anthropic`) if you have an API key.

## Project structure

```
rag-document-qa-assistant/
├── app.py                  # Streamlit chat UI
├── cli_demo.py              # Quick terminal test, no Streamlit needed
├── requirements.txt
├── .env.example
├── sample_data/
│   └── sample_hr_policy.txt # Sample doc so the demo works out of the box
└── src/
    ├── config.py            # All settings in one place
    ├── ingest.py             # Load -> chunk -> embed -> persist to FAISS
    ├── llm_provider.py       # Factory: OpenAI / Anthropic / local HF model
    └── rag_graph.py          # The LangGraph corrective-RAG pipeline
```

## Setup

```bash
git clone <your-repo-url>
cd rag-document-qa-assistant

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env: set LLM_PROVIDER=local to run free with no API key,
# or set it to openai / anthropic and add the matching API key.
```

Build the index (run this once, and again any time you add documents to
`sample_data/`):

```bash
python -m src.ingest
```

Ask a question from the terminal:

```bash
python cli_demo.py "What is the notice period for a Manager?"
```

Or launch the chat UI:

```bash
streamlit run app.py
```

To use your own documents: drop `.pdf`, `.docx`, or `.txt` files into
`sample_data/`, then re-run `python -m src.ingest` (or click "Rebuild index"
in the Streamlit sidebar).

## Example

```
$ python cli_demo.py "How many days notice does a Senior Associate need to give?"

Q: How many days notice does a Senior Associate need to give?
A: A Senior Associate must give 60 days notice, as stated in the notice
   period policy. This can be reduced by paying out the remaining notice
   period with manager approval.
Sources: sample_hr_policy.txt
```

## Possible extensions

- Swap FAISS for a hosted vector DB (Pinecone, Weaviate, pgvector) for
  multi-user / production use
- Add a reranker (e.g. Cohere rerank or a cross-encoder) between retrieval
  and grading for better precision
- Stream tokens in the Streamlit UI instead of waiting for the full answer
- Add conversation memory so follow-up questions can refer to earlier turns
- Swap the local `flan-t5-base` model for a larger open model if running on
  a GPU machine

## Notes on using this for interviews / your resume

This project directly demonstrates: document ingestion pipelines, chunking
strategy, embeddings, vector search, prompt engineering, and — the part most
fresher projects skip — **agentic orchestration with LangGraph** (conditional
routing, a self-correction loop, and bounded retries). Suggested resume
bullet:

> Built a Corrective-RAG document Q&A system (LangChain + LangGraph + FAISS)
> with a self-correcting retrieval loop that grades document relevance and
> rewrites queries on weak retrieval, reducing hallucinated answers on
> out-of-context questions.

## License

MIT — use, modify, and reuse freely.
