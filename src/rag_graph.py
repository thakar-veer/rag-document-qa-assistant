"""Agentic RAG pipeline built with LangGraph.

Implements a lightweight "Corrective RAG" pattern instead of a plain
retrieve-then-generate chain:

    retrieve -> grade_documents -> enough relevant docs?
        yes             -> generate -> END
        no, retries left -> rewrite_query -> retrieve (loop)
        no, out of retries -> generate anyway, flagged as low-confidence

Grading and query-rewriting are what make this "agentic" rather than a
fixed pipeline: the graph changes its own path based on what it finds.
"""
from typing import List, TypedDict

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, END

from . import config
from .llm_provider import get_llm, invoke_llm


class GraphState(TypedDict):
    question: str            # current (possibly rewritten) query used for retrieval
    original_question: str   # the user's original question, used for the final answer
    documents: List[Document]
    generation: str
    retries: int
    low_confidence: bool


def load_vectorstore() -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return FAISS.load_local(
        str(config.INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )


class RAGPipeline:
    """Wraps the compiled LangGraph app behind a simple `.ask()` method."""

    def __init__(self):
        self.llm = get_llm()
        self.vectorstore = load_vectorstore()
        self.graph = self._build_graph()

    # ---------------------------------------------------------------- nodes --

    def _retrieve(self, state: GraphState) -> GraphState:
        state["documents"] = self.vectorstore.similarity_search(
            state["question"], k=config.TOP_K
        )
        return state

    def _grade_documents(self, state: GraphState) -> GraphState:
        """Keep only the chunks the LLM judges actually relevant to the question."""
        relevant = []
        for doc in state["documents"]:
            prompt = (
                "You are grading whether a text snippet is relevant to a question.\n"
                f"Question: {state['question']}\n"
                f"Snippet:\n{doc.page_content}\n\n"
                "Answer with exactly one word: yes or no."
            )
            verdict = invoke_llm(self.llm, prompt).strip().lower()
            if verdict.startswith("y"):
                relevant.append(doc)
        state["documents"] = relevant
        return state

    def _decide_next_step(self, state: GraphState) -> str:
        """Conditional edge: route to generate or to a query rewrite + retry."""
        if state["documents"]:
            return "generate"
        if state["retries"] < config.MAX_QUERY_REWRITES:
            return "rewrite_query"
        state["low_confidence"] = True
        return "generate"

    def _rewrite_query(self, state: GraphState) -> GraphState:
        prompt = (
            "Rewrite the following question to be more specific and easier to "
            "match against a document search index. Return only the rewritten "
            f"question, nothing else.\nQuestion: {state['question']}"
        )
        state["question"] = invoke_llm(self.llm, prompt).strip()
        state["retries"] += 1
        return state

    def _generate(self, state: GraphState) -> GraphState:
        if not state["documents"]:
            state["generation"] = (
                "I couldn't find relevant information in the provided documents "
                "to answer this confidently."
            )
            return state

        context = "\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
            for d in state["documents"]
        )
        prompt = (
            "Answer the question using ONLY the context below. If the context "
            "does not contain the answer, say you don't know -- do not make "
            "anything up.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {state['original_question']}\n"
            "Answer:"
        )
        answer = invoke_llm(self.llm, prompt).strip()
        if state.get("low_confidence"):
            answer += "\n\n(Note: retrieval confidence was low for this answer.)"
        state["generation"] = answer
        return state

    # --------------------------------------------------------------- graph --

    def _build_graph(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("grade_documents", self._grade_documents)
        workflow.add_node("rewrite_query", self._rewrite_query)
        workflow.add_node("generate", self._generate)

        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_conditional_edges(
            "grade_documents",
            self._decide_next_step,
            {"generate": "generate", "rewrite_query": "rewrite_query"},
        )
        workflow.add_edge("rewrite_query", "retrieve")
        workflow.add_edge("generate", END)
        return workflow.compile()

    def ask(self, question: str) -> dict:
        initial_state: GraphState = {
            "question": question,
            "original_question": question,
            "documents": [],
            "generation": "",
            "retries": 0,
            "low_confidence": False,
        }
        final_state = self.graph.invoke(initial_state)
        return {
            "answer": final_state["generation"],
            "sources": sorted(
                {d.metadata.get("source", "unknown") for d in final_state["documents"]}
            ),
            "rewrites_used": final_state["retries"],
        }
