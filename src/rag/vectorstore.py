"""ChromaDB partitioned vector store: one dedicated collection per equipment model."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import get_settings
from src.rag.loader import load_and_chunk_manual

logger = logging.getLogger(__name__)

VALID_MODELS: dict[str, str] = {
    "SGT-800": "manual_sgt_800",
    "SST-400": "manual_sst_400",
    "STC-SV": "manual_stc_sv",
}


def get_collection_name(equipment_model: str) -> str:
    """Map an equipment model to its isolated ChromaDB collection name."""
    normalized = (equipment_model or "").strip().upper()
    if normalized in VALID_MODELS:
        return VALID_MODELS[normalized]
    safe = re.sub(r"[^a-z0-9_]+", "_", normalized.lower()).strip("_")
    raise ValueError(
        f"Unknown equipment model '{equipment_model}'. Valid models: {', '.join(VALID_MODELS)}"
    )


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load local SentenceTransformer embeddings (free, no paid API key required)."""
    settings = get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(
    equipment_model: str,
    persist_dir: Path | None = None,
) -> Chroma:
    """Return the LangChain Chroma vectorstore bound exclusively to `equipment_model`'s collection."""
    settings = get_settings()
    persist = str(persist_dir or settings.chroma_persist_dir)
    collection_name = get_collection_name(equipment_model)
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embeddings(),
        persist_directory=persist,
    )


def ingest_manuals(
    manuals_dir: Path | None = None,
    persist_dir: Path | None = None,
    reset: bool = True,
) -> dict[str, int]:
    """Ingest all PDF manuals into model-partitioned ChromaDB collections."""
    settings = get_settings()
    m_dir = manuals_dir or settings.manuals_dir
    p_dir = persist_dir or settings.chroma_persist_dir
    p_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(p_dir))
    counts: dict[str, int] = {}

    for pdf_path in sorted(m_dir.glob("*.pdf")):
        chunks = load_and_chunk_manual(pdf_path)
        if not chunks:
            continue
        model = chunks[0].metadata["equipment_model"]
        collection_name = get_collection_name(model)

        if reset:
            try:
                client.delete_collection(name=collection_name)
            except Exception:
                pass

        vs = Chroma(
            collection_name=collection_name,
            embedding_function=get_embeddings(),
            persist_directory=str(p_dir),
        )
        ids = [
            f"{model}_p{c.metadata['page']}_s{c.metadata['section_id']}_c{i}"
            for i, c in enumerate(chunks)
        ]
        vs.add_documents(documents=chunks, ids=ids)
        counts[model] = len(chunks)
        logger.info("Ingested %d chunks into collection '%s'", len(chunks), collection_name)

    return counts


def search_manual_partition(
    equipment_model: str,
    query: str,
    top_k: int = 5,
    persist_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Query ONLY the ChromaDB collection belonging to `equipment_model`."""
    vs = get_vectorstore(equipment_model=equipment_model, persist_dir=persist_dir)
    results_with_scores = vs.similarity_search_with_relevance_scores(query, k=top_k)

    formatted: list[dict[str, Any]] = []
    for doc, score in results_with_scores:
        meta = doc.metadata or {}
        formatted.append(
            {
                "text": doc.page_content,
                "section_id": str(meta.get("section_id", "0.0")),
                "section_title": str(meta.get("section_title", "Unknown Section")),
                "page": int(meta.get("page", 1)),
                "source_file": str(meta.get("source_file", f"{equipment_model}_Manual.pdf")),
                "equipment_model": str(meta.get("equipment_model", equipment_model)),
                "safety_critical": bool(meta.get("safety_critical", False)),
                "score": round(float(score), 4),
            }
        )
    return formatted
