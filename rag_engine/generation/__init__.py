"""Builds the context, asks the language model, and checks what it cites."""

from rag_engine.generation.citations import Citation, CitationCheck, check_citations
from rag_engine.generation.context import (
    BuiltContext,
    ContextConfig,
    ContextPassage,
    ExcludedPassage,
    build_context,
    unknown_identifiers,
)
from rag_engine.generation.llm import (
    ChatMessage,
    GenerationConfig,
    LanguageModel,
    LLMError,
    OllamaModel,
    OpenAICompatibleModel,
)
from rag_engine.generation.prompts import INSUFFICIENT_EVIDENCE

__all__ = [
    "INSUFFICIENT_EVIDENCE",
    "BuiltContext",
    "ChatMessage",
    "Citation",
    "CitationCheck",
    "ContextConfig",
    "ContextPassage",
    "ExcludedPassage",
    "GenerationConfig",
    "LLMError",
    "LanguageModel",
    "OllamaModel",
    "OpenAICompatibleModel",
    "build_context",
    "check_citations",
    "unknown_identifiers",
]
