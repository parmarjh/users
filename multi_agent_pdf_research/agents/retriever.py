"""
Agent 2 — Search & Retrieve
Performs semantic search against the FAISS index to find relevant paragraphs.
"""

import numpy as np
import faiss
from typing import List, Optional
from dataclasses import dataclass, field
from rich.console import Console
from rich.table import Table

from sentence_transformers import SentenceTransformer

from ..utils.pdf_utils import TextChunk

console = Console()


@dataclass
class SearchResult:
    """A single search result with score and chunk metadata."""
    rank: int
    score: float
    chunk: TextChunk
    highlights: List[str] = field(default_factory=list)


class RetrieverAgent:
    """
    Agent 2: Search & Retrieve
    - Takes a natural language query
    - Encodes it with the same embedding model
    - Searches FAISS index for top-k most similar chunks
    - Optionally filters by document or page
    - Returns ranked results with relevance scores
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        default_top_k: int = 10,
    ):
        self.model_name = model_name
        self.default_top_k = default_top_k
        self.model: Optional[SentenceTransformer] = None

    def _load_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def search(
        self,
        query: str,
        index: faiss.IndexFlatIP,
        chunks: List[TextChunk],
        top_k: int = None,
        doc_filter: str = None,
        min_score: float = 0.0,
    ) -> List[SearchResult]:
        """
        Perform semantic search.

        Args:
            query: Natural language search query
            index: FAISS index from Agent 1
            chunks: List of TextChunks corresponding to index vectors
            top_k: Number of results to return
            doc_filter: Optional document name filter (substring match)
            min_score: Minimum similarity score threshold

        Returns:
            List of SearchResult objects, ranked by relevance
        """
        console.print(f"\n[bold cyan]━━━ Agent 2: Search & Retrieve ━━━[/bold cyan]")
        console.print(f'  Query: [italic]"{query}"[/italic]')

        top_k = top_k or self.default_top_k
        model = self._load_model()

        # Encode query
        query_vec = model.encode(
            [query],
            normalize_embeddings=True,
        ).astype(np.float32)

        # Search FAISS — retrieve more than needed if filtering
        search_k = min(top_k * 5, index.ntotal) if doc_filter else min(top_k * 2, index.ntotal)
        scores, indices = index.search(query_vec, search_k)

        # Build results
        results = []
        seen_texts = set()  # Deduplicate near-identical chunks

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(chunks):
                continue
            if score < min_score:
                continue

            chunk = chunks[idx]

            # Apply document filter
            if doc_filter and doc_filter.lower() not in chunk.doc_name.lower():
                continue

            # Deduplicate: skip if >90% text overlap with an already-seen chunk
            text_sig = chunk.text[:200].strip().lower()
            if text_sig in seen_texts:
                continue
            seen_texts.add(text_sig)

            results.append(SearchResult(
                rank=len(results) + 1,
                score=float(score),
                chunk=chunk,
            ))

            if len(results) >= top_k:
                break

        console.print(f"  Found [bold]{len(results)}[/bold] relevant passages (top-{top_k})\n")

        return results

    def multi_query_search(
        self,
        queries: List[str],
        index: faiss.IndexFlatIP,
        chunks: List[TextChunk],
        top_k_per_query: int = 5,
    ) -> dict:
        """
        Run multiple queries and merge results by document.
        Useful for comparative analysis across topics.

        Returns:
            dict mapping query -> List[SearchResult]
        """
        console.print(f"\n[bold cyan]━━━ Agent 2: Multi-Query Search ━━━[/bold cyan]")
        console.print(f"  Running {len(queries)} queries...\n")

        all_results = {}
        for q in queries:
            results = self.search(q, index, chunks, top_k=top_k_per_query)
            all_results[q] = results

        return all_results

    @staticmethod
    def display_results(results: List[SearchResult], max_text_len: int = 200):
        """Pretty-print search results as a Rich table."""
        if not results:
            console.print("  [dim]No results found.[/dim]")
            return

        table = Table(title="Search Results", show_lines=True, border_style="dim")
        table.add_column("#", style="bold", width=4)
        table.add_column("Score", style="green", width=7)
        table.add_column("Document", style="cyan", width=30)
        table.add_column("Page", width=5)
        table.add_column("Text", style="dim", max_width=80)

        for r in results:
            text_preview = r.chunk.text[:max_text_len].replace("\n", " ")
            if len(r.chunk.text) > max_text_len:
                text_preview += "..."
            table.add_row(
                str(r.rank),
                f"{r.score:.3f}",
                r.chunk.doc_name[:30],
                str(r.chunk.page_num),
                text_preview,
            )

        console.print(table)
