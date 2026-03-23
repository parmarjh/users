"""
Agent 1: The Librarian — Data Manager
Scans PDFs, extracts text (PyMuPDF), extracts keywords, chunks text,
and indexes metadata into SQLAlchemy/SQLite database.
"""

import os
import re
import hashlib
from collections import Counter
from typing import List, Tuple
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table

import fitz  # PyMuPDF

from ..db.models import Document, Chunk, init_db

console = Console()


class LibrarianAgent:
    """
    The Librarian — scans PDF directories, extracts text with PyMuPDF,
    performs keyword extraction, chunks text with overlapping windows,
    and stores everything in an SQLite database via SQLAlchemy.
    """

    def __init__(
        self,
        db_url: str = "sqlite:///research.db",
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ):
        self.db_url = db_url
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.Session = init_db(db_url)

    def execute(self, pdf_dir: str, force_reindex: bool = False) -> dict:
        """
        Main entry point: scan directory, extract, chunk, index.
        Returns summary dict with chunks for downstream agents.
        """
        console.print("\n[bold green]━━━ 📚 THE LIBRARIAN ━━━[/bold green]")
        console.print(f"  [dim]Role: Data Manager — Scan → Extract → Index → Chunk[/dim]\n")

        # Discover PDFs
        pdf_files = self._discover_pdfs(pdf_dir)
        if not pdf_files:
            console.print("[red]  No PDF files found in directory.[/red]")
            return {"status": "error", "message": "No PDFs found", "chunks": []}

        console.print(f"  Discovered [bold]{len(pdf_files)}[/bold] PDF files\n")

        session = self.Session()
        all_chunks_data = []
        doc_summaries = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task = progress.add_task("  Processing PDFs", total=len(pdf_files))

            for fpath in pdf_files:
                try:
                    doc_id = self._generate_doc_id(fpath)

                    # Check if already indexed
                    existing = session.query(Document).filter_by(doc_id=doc_id).first()
                    if existing and not force_reindex:
                        # Load existing chunks as dicts (avoid detached session issues)
                        existing_chunks = session.query(Chunk).filter_by(doc_id=doc_id).all()
                        for ech in existing_chunks:
                            all_chunks_data.append({
                                "chunk_id": ech.chunk_id,
                                "doc_id": ech.doc_id,
                                "doc_name": existing.file_name,
                                "page_num": ech.page_num,
                                "text": ech.text,
                                "word_count": ech.word_count,
                            })
                        doc_summaries.append({
                            "name": existing.file_name, "pages": existing.page_count,
                            "words": existing.total_words, "chunks": existing.total_chunks,
                            "keywords": existing.keywords[:5] if existing.keywords else [],
                            "status": "cached",
                        })
                        progress.advance(task)
                        continue

                    # Extract text
                    pages = self._extract_text(fpath)
                    if not pages:
                        progress.advance(task)
                        continue

                    # Extract keywords
                    full_text = " ".join(p["text"] for p in pages)
                    keywords = self._extract_keywords(full_text)

                    # Chunk text
                    chunks = self._chunk_text(pages, doc_id, os.path.basename(fpath))

                    # Store in database
                    if existing:
                        session.delete(existing)
                        session.commit()

                    file_size = os.path.getsize(fpath) / 1024
                    doc = Document(
                        doc_id=doc_id,
                        file_name=os.path.basename(fpath),
                        file_path=fpath,
                        file_size_kb=round(file_size, 1),
                        page_count=max(p["page_num"] for p in pages),
                        total_words=sum(c["word_count"] for c in chunks),
                        total_chunks=len(chunks),
                        keywords=keywords,
                    )
                    session.add(doc)

                    for i, ch in enumerate(chunks):
                        chunk_obj = Chunk(
                            chunk_id=ch["chunk_id"],
                            doc_id=doc_id,
                            page_num=ch["page_num"],
                            text=ch["text"],
                            word_count=ch["word_count"],
                            char_start=ch.get("char_start", 0),
                            char_end=ch.get("char_end", 0),
                            embedding_idx=i,
                        )
                        session.add(chunk_obj)
                        all_chunks_data.append(ch)  # return dict, not ORM object

                    session.commit()

                    doc_summaries.append({
                        "name": os.path.basename(fpath), "pages": doc.page_count,
                        "words": doc.total_words, "chunks": doc.total_chunks,
                        "keywords": keywords[:5], "status": "indexed",
                    })

                except Exception as e:
                    console.print(f"  [yellow]Warning: {os.path.basename(fpath)}: {e}[/yellow]")
                    session.rollback()

                progress.advance(task)

        session.close()

        # Display summary table
        self._display_summary(doc_summaries)

        console.print(f"\n  [bold green]✓ Librarian complete[/bold green] — "
                      f"{len(doc_summaries)} docs, {len(all_chunks_data)} chunks indexed\n")

        return {
            "status": "success",
            "documents": len(doc_summaries),
            "total_chunks": len(all_chunks_data),
            "chunks": all_chunks_data,
            "summaries": doc_summaries,
        }

    def _discover_pdfs(self, pdf_dir: str) -> List[str]:
        """Recursively find all PDF files."""
        pdfs = []
        for root, _, files in os.walk(pdf_dir):
            for f in files:
                if f.lower().endswith(".pdf"):
                    pdfs.append(os.path.join(root, f))
        return sorted(pdfs)

    def _extract_text(self, file_path: str) -> List[dict]:
        """Extract text from PDF using PyMuPDF (fitz)."""
        pages = []
        try:
            doc = fitz.open(file_path)
            for i, page in enumerate(doc, start=1):
                text = page.get_text("text")
                text = self._clean_text(text)
                if text.strip():
                    pages.append({"page_num": i, "text": text})
            doc.close()
        except Exception as e:
            console.print(f"  [yellow]PyMuPDF extraction failed: {e}[/yellow]")
        return pages

    def _extract_keywords(self, text: str, top_n: int = 20) -> List[str]:
        """Frequency-based keyword extraction."""
        words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
        stopwords = {
            "the", "and", "for", "that", "this", "with", "from", "have", "not",
            "are", "but", "was", "were", "been", "being", "they", "their", "will",
            "which", "when", "what", "your", "into", "also", "each", "can", "all",
            "has", "its", "may", "than", "more", "other", "some", "such", "these",
            "only", "should", "could", "would", "about", "there", "then", "them",
        }
        filtered = [w for w in words if w not in stopwords and len(w) > 3]
        freq = Counter(filtered)
        return [word for word, _ in freq.most_common(top_n)]

    def _chunk_text(
        self, pages: List[dict], doc_id: str, doc_name: str
    ) -> List[dict]:
        """Overlapping sliding window chunking."""
        chunks = []
        counter = 0

        for page_data in pages:
            page_num = page_data["page_num"]
            words = page_data["text"].split()
            if not words:
                continue

            start = 0
            while start < len(words):
                end = min(start + self.chunk_size, len(words))
                chunk_words = words[start:end]
                chunk_text = " ".join(chunk_words)
                char_start = len(" ".join(words[:start]))

                chunks.append({
                    "chunk_id": f"{doc_id}_p{page_num}_c{counter}",
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "page_num": page_num,
                    "text": chunk_text,
                    "word_count": len(chunk_words),
                    "char_start": char_start,
                    "char_end": char_start + len(chunk_text),
                })
                counter += 1

                if end >= len(words):
                    break
                start = end - self.chunk_overlap

        return chunks

    def _generate_doc_id(self, file_path: str) -> str:
        name = os.path.basename(file_path)
        h = hashlib.md5(file_path.encode()).hexdigest()[:8]
        safe = re.sub(r"[^a-zA-Z0-9]", "_", os.path.splitext(name)[0])[:30]
        return f"{safe}_{h}"

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        return text.strip()

    def _display_summary(self, summaries: List[dict]):
        """Display processing results as a Rich table."""
        if not summaries:
            return
        table = Table(title="📚 Librarian — Document Index", border_style="green", show_lines=True)
        table.add_column("Document", style="cyan", max_width=40)
        table.add_column("Pages", justify="right", width=6)
        table.add_column("Words", justify="right", width=8)
        table.add_column("Chunks", justify="right", width=7)
        table.add_column("Top Keywords", style="dim", max_width=35)
        table.add_column("Status", width=8)

        for s in summaries:
            kw = ", ".join(s.get("keywords", [])[:4])
            status_style = "green" if s["status"] == "indexed" else "dim"
            table.add_row(
                s["name"][:40], str(s["pages"]), str(s["words"]),
                str(s["chunks"]), kw, f"[{status_style}]{s['status']}[/{status_style}]"
            )
        console.print(table)
