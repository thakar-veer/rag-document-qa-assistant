"""Quick command-line demo, no Streamlit required.

Usage:
    python -m src.ingest                        # build the index (first run only)
    python cli_demo.py "What is the notice period for resignation?"
"""
import sys

from src.rag_graph import RAGPipeline


def main():
    question = " ".join(sys.argv[1:]) or "What is this document about?"
    pipeline = RAGPipeline()
    result = pipeline.ask(question)

    print(f"\nQ: {question}")
    print(f"A: {result['answer']}")
    if result["sources"]:
        print(f"Sources: {', '.join(result['sources'])}")
    if result["rewrites_used"]:
        print(f"(query rewritten {result['rewrites_used']} time(s))")


if __name__ == "__main__":
    main()
