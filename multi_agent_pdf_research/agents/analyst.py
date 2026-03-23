"""
Agent 3: The Analyst — Insight Agent
Analyzes retrieved context using LLMs (or extractive fallback).
Supports 4 modes: analyze, summarize, compare, develop.
"""

import os
import json
from datetime import datetime
from typing import List, Optional
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

from ..utils.llm_providers import build_prompt, call_llm
from ..db.models import AnalysisLog, init_db

console = Console()


class AnalystAgent:
    """
    The Analyst — takes retrieved context from the Researcher and generates
    structured insights using LLMs. Supports 4 analysis modes:

    - analyze:   Deep analysis with findings, patterns, conclusions
    - summarize: Concise executive summary with key points
    - compare:   Comparative matrix with strengths/weaknesses
    - develop:   Idea development with roadmap and architecture
    """

    MODES = ["analyze", "summarize", "compare", "develop"]

    def __init__(
        self,
        llm_provider: str = "none",
        model_name: str = None,
        db_url: str = "sqlite:///research.db",
        temperature: float = 0.3,
        max_tokens: int = 4000,
    ):
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.db_url = db_url
        self.Session = init_db(db_url)

    def execute(
        self,
        query: str,
        context_chunks: list,
        mode: str = "analyze",
    ) -> str:
        """
        Run analysis in the specified mode.

        Args:
            query: The research question
            context_chunks: SearchResult objects or dicts with text
            mode: One of 'analyze', 'summarize', 'compare', 'develop'

        Returns:
            Formatted analysis text (markdown)
        """
        if mode not in self.MODES:
            console.print(f"[yellow]Unknown mode '{mode}', defaulting to 'analyze'[/yellow]")
            mode = "analyze"

        mode_labels = {
            "analyze": "Deep Analysis",
            "summarize": "Summary",
            "compare": "Comparison",
            "develop": "Idea Development",
        }

        console.print(f"\n[bold magenta]━━━ 🧠 THE ANALYST — {mode_labels[mode]} ━━━[/bold magenta]")
        console.print(f"  [dim]Role: Insight Agent — {mode_labels[mode]} Mode[/dim]")
        console.print(f"  [dim]Provider: {self.llm_provider} | Model: {self.model_name or 'default'}[/dim]\n")

        if not context_chunks:
            return "No context available for analysis."

        # Normalize chunks for prompt building
        normalized = self._normalize_chunks(context_chunks)

        # Build mode-specific prompt
        prompt = build_prompt(query, normalized, mode=mode)

        # Call LLM
        console.print(f"  Generating {mode_labels[mode].lower()} for [bold]{len(normalized)}[/bold] passages...")
        result = call_llm(
            prompt=prompt,
            provider=self.llm_provider,
            model_name=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        # Log to database
        self._log_analysis(query, mode, len(normalized), result)

        console.print(f"  [bold magenta]✓ Analyst complete[/bold magenta]\n")
        return result

    # Convenience methods for each mode
    def analyze(self, query: str, context_chunks: list) -> str:
        return self.execute(query, context_chunks, mode="analyze")

    def summarize(self, query: str, context_chunks: list) -> str:
        return self.execute(query, context_chunks, mode="summarize")

    def compare(self, query: str, context_chunks: list) -> str:
        return self.execute(query, context_chunks, mode="compare")

    def develop(self, query: str, context_chunks: list) -> str:
        return self.execute(query, context_chunks, mode="develop")

    def display_result(self, result: str):
        """Pretty-print analysis result."""
        console.print(Panel(Markdown(result), border_style="magenta", title="🧠 Analysis Report"))

    def export_result(
        self,
        result: str,
        output_dir: str = "reports",
        query: str = "",
        mode: str = "analyze",
    ) -> str:
        """Export result to markdown file."""
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{mode}_{timestamp}.md"
        filepath = os.path.join(output_dir, filename)

        header = (
            f"---\n"
            f"query: \"{query}\"\n"
            f"mode: {mode}\n"
            f"provider: {self.llm_provider}\n"
            f"model: {self.model_name or 'default'}\n"
            f"generated: {datetime.now().isoformat()}\n"
            f"---\n\n"
        )

        with open(filepath, "w") as f:
            f.write(header + result)

        console.print(f"  Exported to [bold]{filepath}[/bold]")
        return filepath

    def _normalize_chunks(self, chunks: list) -> list:
        """Normalize various chunk formats into a consistent structure."""
        normalized = []
        for ch in chunks:
            if hasattr(ch, "text") and hasattr(ch, "doc_name"):
                # SearchResult-like
                normalized.append(ch)
            elif hasattr(ch, "text") and hasattr(ch, "doc_id"):
                # Chunk ORM object — create a simple wrapper
                class _Wrapper:
                    pass
                w = _Wrapper()
                w.text = ch.text
                w.doc_name = ch.doc_id
                w.page_num = ch.page_num
                normalized.append(w)
            elif isinstance(ch, dict):
                class _Wrapper:
                    pass
                w = _Wrapper()
                w.text = ch.get("text", "")
                w.doc_name = ch.get("doc_name", ch.get("doc_id", ""))
                w.page_num = ch.get("page_num", 0)
                normalized.append(w)
        return normalized

    def _log_analysis(self, query: str, mode: str, chunks_used: int, result: str):
        """Log analysis run to database."""
        try:
            session = self.Session()
            log = AnalysisLog(
                query=query,
                mode=mode,
                llm_provider=self.llm_provider,
                model_name=self.model_name or "default",
                chunks_used=chunks_used,
                result_preview=result[:500],
            )
            session.add(log)
            session.commit()
            session.close()
        except Exception:
            pass  # Non-critical, don't break pipeline
