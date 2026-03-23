"""
Agent 2: The Researcher — Extraction Agent
Embeds text into vectors, stores in FAISS, performs semantic search
for one-to-one accurate context retrieval.
"""

import os
import pickle
import numpy as np
import faiss
from typing import List, Optional
from dataclasses import dataclass, field
from rich.console import Console
from rich.table import Table

from sentence_transformers import SentenceTransformer

console = Console()


@dataclass
class SearchResult:
    """A single search result with relevance score."""
    rank: int
    score: float
    chunk_id: str
    doc_name: str
    page_num: int
    text: str
    word_count: int

    def __repr__(self):
        return f"SearchResult(#{self.rank} score={self.score:.3f} {self.doc_name} p.{self.page_num})"


class ResearcherAgent:
    """
    The Researcher — embeds text chunks into vectors using Sentence Transformers,
    stores them in a FAISS index (IndexFlatL2 converted to similarity scores),
    and performs semantic search for accurate context retrieval.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        index_dir: str = "data",
    ):
        self.model_name = model_name
        self.index_dir = index_dir
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunk_map: List[dict] = []  # maps FAISS idx -> chunk metadata
        self.embeddings: Optional[np.ndarray] = None

    def _load_model(self):
        if self.model is None:
            console.print(f"  [dim]Loading embedding model: {self.model_name}[/dim]")
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def execute(self, chunks) -> dict:
        """
        Build FAISS index from chunks.
        Accepts either list of Chunk ORM objects or list of dicts.
        """
        console.print("\n[bold cyan]━━━ 🔍 THE RESEARCHER ━━━[/bold cyan]")
        console.print(f"  [dim]Role: Extraction Agent — Embed → Store → Search → Retrieve[/dim]\n")

        if not chunks:
            console.print("[red]  No chunks to index.[/red]")
            return {"status": "error"}

        # Normalize chunk data
        self.chunk_map = []
        texts = []
        for ch in chunks:
            if hasattr(ch, "text"):
                # ORM Chunk object
                doc_name = ""
                if hasattr(ch, "document") and ch.document:
                    doc_name = ch.document.file_name
                self.chunk_map.append({
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "doc_name": doc_name or ch.doc_id,
                    "page_num": ch.page_num,
                    "text": ch.text,
                    "word_count": ch.word_count,
                })
                texts.append(ch.text)
            elif isinstance(ch, dict):
                self.chunk_map.append(ch)
                texts.append(ch["text"])

        console.print(f"  Indexing [bold]{len(texts)}[/bold] text chunks")

        # Generate embeddings
        model = self._load_model()
        console.print("  Generating embeddings...")
        self.embeddings = model.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,
            batch_size=64,
        )

        # Build FAISS index (Inner Product on normalized vectors = cosine similarity)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings.astype(np.float32))

        console.print(f"  FAISS index: [bold]{self.index.ntotal}[/bold] vectors, dim={dim}")

        # Save to disk
        self._save_index()

        console.print(f"  [bold cyan]✓ Researcher complete[/bold cyan] — index ready\n")

        return {
            "status": "success",
            "vectors": self.index.ntotal,
            "dimension": dim,
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        doc_filter: str = None,
        min_score: float = 0.0,
    ) -> List[SearchResult]:
        """
        Semantic similarity search.
        Returns ranked SearchResult objects.
        """
        console.print(f"\n[bold cyan]━━━ 🔍 THE RESEARCHER — Search ━━━[/bold cyan]")
        console.print(f'  Query: [italic]"{query}"[/italic]')

        if self.index is None or self.index.ntotal == 0:
            # Try loading from disk
            self._load_index()
            if self.index is None:
                console.print("[red]  No index available. Run execute() first.[/red]")
                return []

        model = self._load_model()

        # Encode query
        query_vec = model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)

        # Search
        search_k = min(top_k * 4, self.index.ntotal) if doc_filter else min(top_k * 2, self.index.ntotal)
        scores, indices = self.index.search(query_vec, search_k)

        # Build results
        results = []
        seen = set()

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunk_map):
                continue
            if score < min_score:
                continue

            chunk = self.chunk_map[idx]

            # Document filter
            if doc_filter:
                doc_name = chunk.get("doc_name", "")
                if doc_filter.lower() not in doc_name.lower():
                    continue

            # Deduplicate
            sig = chunk["text"][:150].strip().lower()
            if sig in seen:
                continue
            seen.add(sig)

            results.append(SearchResult(
                rank=len(results) + 1,
                score=float(score),
                chunk_id=chunk.get("chunk_id", ""),
                doc_name=chunk.get("doc_name", ""),
                page_num=chunk.get("page_num", 0),
                text=chunk["text"],
                word_count=chunk.get("word_count", len(chunk["text"].split())),
            ))

            if len(results) >= top_k:
                break

        console.print(f"  Found [bold]{len(results)}[/bold] relevant passages\n")
        return results

    def display_results(self, results: List[SearchResult], max_text_len: int = 150):
        """Pretty-print search results."""
        if not results:
            console.print("  [dim]No results found.[/dim]")
            return

        table = Table(title="🔍 Researcher — Search Results", show_lines=True, border_style="cyan")
        table.add_column("#", width=4, style="bold")
        table.add_column("Score", width=7, style="green")
        table.add_column("Document", width=28, style="cyan")
        table.add_column("Pg", width=4)
        table.add_column("Text", max_width=70, style="dim")

        for r in results:
            preview = r.text[:max_text_len].replace("\n", " ")
            if len(r.text) > max_text_len:
                preview += "..."
            table.add_row(str(r.rank), f"{r.score:.3f}", r.doc_name[:28], str(r.page_num), preview)

        console.print(table)

    def _save_index(self):
        """Persist FAISS index and chunk map to disk."""
        os.makedirs(self.index_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(self.index_dir, "vectors.faiss"))
        with open(os.path.join(self.index_dir, "chunk_map.pkl"), "wb") as f:
            pickle.dump(self.chunk_map, f)
        if self.embeddings is not None:
            np.save(os.path.join(self.index_dir, "embeddings.npy"), self.embeddings)
        console.print(f"  Index saved to [dim]{self.index_dir}/[/dim]")

    def _load_index(self):
        """Load FAISS index and chunk map from disk."""
        idx_path = os.path.join(self.index_dir, "vectors.faiss")
        map_path = os.path.join(self.index_dir, "chunk_map.pkl")
        if os.path.exists(idx_path) and os.path.exists(map_path):
            self.index = faiss.read_index(idx_path)
            with open(map_path, "rb") as f:
                self.chunk_map = pickle.load(f)
            emb_path = os.path.join(self.index_dir, "embeddings.npy")
            if os.path.exists(emb_path):
                self.embeddings = np.load(emb_path)
            console.print(f"  Loaded index: {self.index.ntotal} vectors, {len(self.chunk_map)} chunks")
