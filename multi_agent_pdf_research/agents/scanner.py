"""
Agent 1 — Scanner & Indexer
Processes PDF files, extracts text, creates embeddings, builds FAISS index.
"""

import os
import pickle
import numpy as np
import faiss
from typing import List, Optional
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from sentence_transformers import SentenceTransformer

from ..utils.pdf_utils import (
    extract_text_from_pdf,
    chunk_text,
    generate_doc_id,
    get_document_info,
    TextChunk,
    DocumentInfo,
)

console = Console()


class ScannerAgent:
    """
    Agent 1: Scan & Index
    - Scans a directory for PDF files
    - Extracts text page by page
    - Chunks text with overlap for context preservation
    - Creates sentence embeddings
    - Builds a FAISS vector index for fast retrieval
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 300,
        chunk_overlap: int = 60,
        index_dir: str = "data",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index_dir = index_dir
        self.model_name = model_name

        self.chunks: List[TextChunk] = []
        self.documents: List[DocumentInfo] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index: Optional[faiss.IndexFlatIP] = None
        self.model: Optional[SentenceTransformer] = None

    def _load_model(self):
        if self.model is None:
            console.print(f"  [dim]Loading embedding model: {self.model_name}[/dim]")
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def scan_directory(self, pdf_dir: str) -> List[str]:
        """Find all PDF files in a directory."""
        pdf_files = []
        for root, _, files in os.walk(pdf_dir):
            for f in files:
                if f.lower().endswith(".pdf"):
                    pdf_files.append(os.path.join(root, f))
        pdf_files.sort()
        return pdf_files

    def process(self, pdf_dir: str) -> dict:
        """
        Main pipeline: scan directory -> extract -> chunk -> embed -> index.
        Returns a summary dict.
        """
        console.print("\n[bold green]━━━ Agent 1: Scanner & Indexer ━━━[/bold green]")

        # Step 1: Discover PDFs
        pdf_files = self.scan_directory(pdf_dir)
        if not pdf_files:
            console.print("[red]No PDF files found.[/red]")
            return {"status": "error", "message": "No PDFs found"}

        console.print(f"  Found [bold]{len(pdf_files)}[/bold] PDF files\n")

        # Step 2: Extract and chunk
        all_chunks = []
        all_docs = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task = progress.add_task("  Extracting & chunking", total=len(pdf_files))

            for fpath in pdf_files:
                doc_id = generate_doc_id(fpath)
                doc_name = os.path.basename(fpath)

                try:
                    pages = extract_text_from_pdf(fpath)
                    chunks = chunk_text(
                        pages, doc_id, doc_name,
                        chunk_size=self.chunk_size,
                        overlap=self.chunk_overlap,
                    )
                    if chunks:
                        doc_info = get_document_info(fpath, chunks)
                        all_chunks.extend(chunks)
                        all_docs.append(doc_info)
                except Exception as e:
                    console.print(f"  [yellow]Warning: Failed to process {doc_name}: {e}[/yellow]")

                progress.advance(task)

        self.chunks = all_chunks
        self.documents = all_docs

        console.print(f"  Extracted [bold]{len(all_chunks)}[/bold] chunks from [bold]{len(all_docs)}[/bold] documents\n")

        # Step 3: Create embeddings
        model = self._load_model()
        texts = [c.text for c in all_chunks]

        console.print("  Creating embeddings...")
        self.embeddings = model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,
            batch_size=64,
        )
        console.print(f"  Embeddings shape: [bold]{self.embeddings.shape}[/bold]\n")

        # Step 4: Build FAISS index (Inner Product for cosine similarity on normalized vectors)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings.astype(np.float32))
        console.print(f"  FAISS index built: [bold]{self.index.ntotal}[/bold] vectors, dim={dim}\n")

        # Step 5: Save to disk
        self._save_index()

        summary = {
            "status": "success",
            "documents_processed": len(all_docs),
            "total_chunks": len(all_chunks),
            "embedding_dim": dim,
            "index_size": self.index.ntotal,
            "documents": [
                {
                    "name": d.file_name,
                    "pages": d.page_count,
                    "words": d.total_words,
                    "chunks": d.total_chunks,
                    "size_kb": d.file_size_kb,
                }
                for d in all_docs
            ],
        }

        console.print("[bold green]  ✓ Agent 1 complete — index ready[/bold green]\n")
        return summary

    def _save_index(self):
        """Persist index, chunks, and document info to disk."""
        os.makedirs(self.index_dir, exist_ok=True)

        faiss.write_index(self.index, os.path.join(self.index_dir, "vectors.faiss"))

        with open(os.path.join(self.index_dir, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)

        with open(os.path.join(self.index_dir, "documents.pkl"), "wb") as f:
            pickle.dump(self.documents, f)

        with open(os.path.join(self.index_dir, "embeddings.npy"), "wb") as f:
            np.save(f, self.embeddings)

        console.print(f"  Index saved to [dim]{self.index_dir}/[/dim]")

    def load_index(self):
        """Load a previously saved index from disk."""
        self.index = faiss.read_index(os.path.join(self.index_dir, "vectors.faiss"))

        with open(os.path.join(self.index_dir, "chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)

        with open(os.path.join(self.index_dir, "documents.pkl"), "rb") as f:
            self.documents = pickle.load(f)

        with open(os.path.join(self.index_dir, "embeddings.npy"), "rb") as f:
            self.embeddings = np.load(f)

        console.print(f"  Loaded index: {self.index.ntotal} vectors, {len(self.chunks)} chunks")
