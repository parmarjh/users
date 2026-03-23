"""
PDF Processing Utilities — text extraction, chunking, and metadata.
"""

import os
import re
import hashlib
from dataclasses import dataclass, field
from typing import List, Optional

import pdfplumber


@dataclass
class TextChunk:
    """A chunk of text extracted from a PDF with metadata."""
    chunk_id: str
    doc_id: str
    doc_name: str
    page_num: int
    text: str
    char_start: int
    char_end: int
    word_count: int
    metadata: dict = field(default_factory=dict)

    def __repr__(self):
        preview = self.text[:80].replace("\n", " ")
        return f"TextChunk({self.doc_name} p.{self.page_num} | {self.word_count}w | '{preview}...')"


@dataclass
class DocumentInfo:
    """Metadata about a processed PDF document."""
    doc_id: str
    file_path: str
    file_name: str
    page_count: int
    total_words: int
    total_chunks: int
    file_size_kb: float
    metadata: dict = field(default_factory=dict)


def extract_text_from_pdf(file_path: str) -> List[dict]:
    """
    Extract text from a PDF file, page by page.
    Returns list of {page_num, text} dicts.
    """
    pages = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = _clean_text(text)
            if text.strip():
                pages.append({"page_num": i, "text": text})
    return pages


def chunk_text(
    pages: List[dict],
    doc_id: str,
    doc_name: str,
    chunk_size: int = 500,
    overlap: int = 80,
) -> List[TextChunk]:
    """
    Split extracted page texts into overlapping chunks.
    chunk_size and overlap are in words.
    """
    chunks = []
    chunk_counter = 0

    for page_data in pages:
        page_num = page_data["page_num"]
        text = page_data["text"]
        words = text.split()

        if len(words) == 0:
            continue

        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_text_str = " ".join(chunk_words)

            # Calculate character positions (approximate)
            char_start = len(" ".join(words[:start]))
            char_end = char_start + len(chunk_text_str)

            chunk_id = f"{doc_id}_p{page_num}_c{chunk_counter}"
            chunks.append(TextChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                doc_name=doc_name,
                page_num=page_num,
                text=chunk_text_str,
                char_start=char_start,
                char_end=char_end,
                word_count=len(chunk_words),
            ))
            chunk_counter += 1

            if end >= len(words):
                break
            start = end - overlap

    return chunks


def generate_doc_id(file_path: str) -> str:
    """Generate a unique document ID from file path."""
    name = os.path.basename(file_path)
    h = hashlib.md5(file_path.encode()).hexdigest()[:8]
    safe_name = re.sub(r"[^a-zA-Z0-9]", "_", os.path.splitext(name)[0])[:30]
    return f"{safe_name}_{h}"


def get_document_info(file_path: str, chunks: List[TextChunk]) -> DocumentInfo:
    """Build DocumentInfo from file path and its chunks."""
    page_count = max((c.page_num for c in chunks), default=0)
    total_words = sum(c.word_count for c in chunks)
    file_size = os.path.getsize(file_path) / 1024

    return DocumentInfo(
        doc_id=chunks[0].doc_id if chunks else generate_doc_id(file_path),
        file_path=file_path,
        file_name=os.path.basename(file_path),
        page_count=page_count,
        total_words=total_words,
        total_chunks=len(chunks),
        file_size_kb=round(file_size, 1),
    )


def _clean_text(text: str) -> str:
    """Clean extracted text: normalize whitespace, remove control chars."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()
