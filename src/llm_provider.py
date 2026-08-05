"""Thin factory around LangChain LLMs/chat models.

The rest of the app just calls `get_llm()` and `invoke_llm(llm, prompt)` --
it never needs to know whether the answer is coming from OpenAI, Anthropic,
or a small local Hugging Face model.
"""
from typing import Any

from . import config


def get_llm() -> Any:
    """Return a LangChain-compatible LLM based on config.LLM_PROVIDER."""
    provider = config.LLM_PROVIDER.lower()

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")
        return ChatOpenAI(model=config.OPENAI_MODEL, api_key=config.OPENAI_API_KEY, temperature=0)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if not config.ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
        return ChatAnthropic(
            model=config.ANTHROPIC_MODEL, api_key=config.ANTHROPIC_API_KEY, temperature=0
        )

    if provider == "local":
        from langchain_huggingface import HuggingFacePipeline
        from transformers import pipeline as hf_pipeline

        pipe = hf_pipeline(
            "text2text-generation",
            model=config.LOCAL_MODEL,
            max_new_tokens=256,
        )
        return HuggingFacePipeline(pipeline=pipe)

    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}. Use openai, anthropic, or local.")


def invoke_llm(llm: Any, prompt: str) -> str:
    """Call any supported LLM/chat model with a plain string, return plain text.

    Chat models (OpenAI, Anthropic) return a message object with `.content`.
    Plain LLM wrappers (the local HF pipeline) return a raw string. This
    normalizes both so the calling code never has to branch on provider.
    """
    result = llm.invoke(prompt)
    return getattr(result, "content", result)
