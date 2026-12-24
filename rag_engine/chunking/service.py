"""Applies a chunking strategy to an ingested document."""

import uuid

from rag_engine.chunking.models import Chunk, ChunkingConfig, ChunkingStrategy, EmbedTexts
from rag_engine.chunking.strategies import recursive, semantic, sliding_window, trim
from rag_engine.ingestion.models import IngestedDocument

_ID_NAMESPACE = uuid.UUID("6f1b1f0e-6f0a-4b7e-9c55-2f8d1c9a7e41")


def chunk_document(
    document: IngestedDocument,
    config: ChunkingConfig,
    *,
    knowledge_base_id: str,
    embed: EmbedTexts | None = None,
) -> list[Chunk]:
    """Divide a document into chunks.

    Chunk IDs are derived from the document ID, settings and position, so chunking the same
    document again with the same settings gives the same IDs.

    Args:
        document: The document to divide.
        config: Strategy and sizes.
        knowledge_base_id: Recorded on every chunk.
        embed: Embeds sentences. Required by semantic chunking only.

    Raises:
        ValueError: If semantic chunking is requested without ``embed``.
    """
    text, size = document.text, config.chunk_size
    match config.strategy:
        case ChunkingStrategy.FIXED:
            spans = sliding_window(text, size, 0)
        case ChunkingStrategy.SLIDING:
            spans = sliding_window(text, size, config.overlap)
        case ChunkingStrategy.RECURSIVE:
            spans = recursive(text, size, config.overlap)
        case ChunkingStrategy.SEMANTIC:
            if embed is None:
                raise ValueError("Semantic chunking needs an embed function.")
            spans = semantic(text, size, config.breakpoint_percentile, embed)

    return [
        Chunk(
            chunk_id=str(
                uuid.uuid5(_ID_NAMESPACE, f"{document.document_id}|{config.fingerprint}|{index}")
            ),
            document_id=document.document_id,
            knowledge_base_id=knowledge_base_id,
            index=index,
            text=text[start:end],
            char_start=start,
            char_end=end,
            page_start=document.page_at(start),
            page_end=document.page_at(end - 1),
            strategy=config.strategy,
        )
        for index, (start, end) in enumerate(trim(text, spans))
    ]
