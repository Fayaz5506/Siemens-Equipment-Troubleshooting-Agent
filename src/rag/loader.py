"""PDF manual loader with numbered section extraction and metadata-preserving chunking."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SECTION_HEADER_RE = re.compile(
    r"^\s*(\d+\.\d+(?:\.\d+)?)\s+([A-Z\[][^\n]{3,120})$", re.MULTILINE
)


def extract_model_from_filename(pdf_path: Path) -> str:
    """Derive equipment model identifier from manual filename (e.g., SGT-800_Manual.pdf -> SGT-800)."""
    stem = pdf_path.stem
    if "_" in stem:
        return stem.split("_", 1)[0].upper()
    return stem.upper()


def parse_section_metadata(text: str) -> tuple[str, str, bool]:
    """Extract section_id, section_title, and safety_critical tag from page text."""
    match = SECTION_HEADER_RE.search(text)
    if match:
        section_id = match.group(1).strip()
        section_title = match.group(2).strip()
    else:
        section_id = "0.0"
        section_title = "General Reference"

    is_safety = (
        section_id.startswith("7.")
        or "SAFETY-CRITICAL" in section_title.upper()
        or "SAFETY-CRITICAL" in text.upper()
    )
    return section_id, section_title, is_safety


def load_and_chunk_manual(
    pdf_path: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Load a PDF manual via PyPDFLoader and split into metadata-enriched chunks."""
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    model = extract_model_from_filename(pdf_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []
    last_section_id = "1.1"
    last_section_title = f"{model} Overview"
    last_safety = False

    for page_doc in pages:
        raw_text = page_doc.page_content or ""
        page_num = int(page_doc.metadata.get("page", 0)) + 1  # 1-indexed

        section_id, section_title, is_safety = parse_section_metadata(raw_text)
        if section_id == "0.0":
            section_id = last_section_id
            section_title = last_section_title
            is_safety = last_safety
        else:
            last_section_id = section_id
            last_section_title = section_title
            last_safety = is_safety

        split_docs = splitter.create_documents(
            texts=[raw_text],
            metadatas=[
                {
                    "equipment_model": model,
                    "source_file": pdf_path.name,
                    "page": page_num,
                    "section_id": section_id,
                    "section_title": section_title,
                    "safety_critical": bool(is_safety),
                }
            ],
        )
        for idx, chunk in enumerate(split_docs):
            chunk.metadata["chunk_index"] = idx
            all_chunks.append(chunk)

    return all_chunks
