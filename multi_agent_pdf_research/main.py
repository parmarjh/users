#!/usr/bin/env python3
"""
Multi-Agent PDF Research System v2.0

3 Specialized Agents Working in Pipeline:
  📚 The Librarian  — Scan → Extract → Index → Chunk
  🔍 The Researcher — Embed → Store → Search → Retrieve
  🧠 The Analyst    — Analyze → Summarize → Compare → Report

Usage:
  python main.py                                    # Default analysis
  python main.py --query "your question"            # Single query
  python main.py --query "question" --mode compare  # Specific mode
  python main.py --god                              # God Mode
  python main.py --interactive                      # REPL mode
  python main.py --provider openrouter              # Use OpenRouter LLM
  python main.py --provider ollama --model llama3.2 # Use local Ollama
"""

import sys
import os
import argparse

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load .env if present
try:
    from dotenv import load_dotenv
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)
    else:
        load_dotenv()  # Try CWD
except ImportError:
    pass

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from multi_agent_pdf_research.pipeline import MultiAgentPipeline

console = Console()

BANNER = """
[bold white]Multi-Agent PDF Research System[/bold white] [dim]v2.0[/dim]

[bold green]📚 The Librarian[/bold green]   Scan → Extract → Index → Chunk   [dim]PyMuPDF · SQLAlchemy · SQLite[/dim]
[bold cyan]🔍 The Researcher[/bold cyan]  Embed → Store → Search → Retrieve [dim]Sentence Transformers · FAISS[/dim]
[bold magenta]🧠 The Analyst[/bold magenta]    Analyze → Summarize → Compare    [dim]OpenRouter · Gemini · Ollama[/dim]
"""

FEATURES = """[dim]Features:[/dim]
  🤖 3 Specialized Agents    📚 PDF Processing (PyMuPDF)    ⚡ God Mode
  🔍 Semantic Search (FAISS)  🧠 Multi-LLM Support          📊 4 Analysis Modes
  🗄️  SQLite Metadata DB       📐 Persistent Vector Index     🔌 Interactive REPL
"""


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Agent PDF Research System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
               "  python main.py --query 'system architecture' --mode analyze\n"
               "  python main.py --god --provider gemini\n"
               "  python main.py --interactive --provider ollama --model llama3.2\n",
    )

    # Core options
    parser.add_argument("--pdf-dir", default="/workspace/uploads",
                        help="Directory containing PDF files")
    parser.add_argument("--query", "-q", type=str, default=None,
                        help="Research query")
    parser.add_argument("--mode", "-m", type=str, default="analyze",
                        choices=["analyze", "summarize", "compare", "develop"],
                        help="Analysis mode (default: analyze)")
    parser.add_argument("--top-k", type=int, default=12,
                        help="Number of passages to retrieve (default: 12)")

    # Modes
    parser.add_argument("--god", action="store_true",
                        help="God Mode: mass ingest + global master report")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Interactive REPL mode")

    # LLM configuration
    parser.add_argument("--provider", type=str, default="none",
                        choices=["none", "openrouter", "gemini", "openai", "ollama"],
                        help="LLM provider (default: none = extractive)")
    parser.add_argument("--model", type=str, default=None,
                        help="LLM model name (provider-specific)")

    # Index options
    parser.add_argument("--chunk-size", type=int, default=500,
                        help="Words per chunk (default: 500)")
    parser.add_argument("--chunk-overlap", type=int, default=80,
                        help="Overlap between chunks (default: 80)")
    parser.add_argument("--force-reindex", action="store_true",
                        help="Force re-indexing of all PDFs")
    parser.add_argument("--doc-filter", type=str, default=None,
                        help="Filter results to a specific document (substring match)")

    args = parser.parse_args()

    # Display banner
    console.print(Panel.fit(BANNER + FEATURES, border_style="bold"))

    # Resolve paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    report_dir = os.path.join(base_dir, "reports")

    # LLM provider info
    provider_info = Table.grid(padding=(0, 2))
    provider_info.add_row("[dim]LLM Provider:[/dim]", f"[bold]{args.provider}[/bold]")
    if args.model:
        provider_info.add_row("[dim]Model:[/dim]", f"[bold]{args.model}[/bold]")
    provider_info.add_row("[dim]PDF Directory:[/dim]", f"[dim]{args.pdf_dir}[/dim]")
    console.print(provider_info)

    # Initialize pipeline
    pipeline = MultiAgentPipeline(
        pdf_dir=args.pdf_dir,
        data_dir=data_dir,
        report_dir=report_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        llm_provider=args.provider,
        llm_model=args.model,
    )

    # Display agent table
    pipeline.display_agent_table()

    # ── Dispatch ──────────────────────────────────────────

    if args.interactive:
        pipeline.interactive()

    elif args.god:
        result = pipeline.god_mode(top_k=args.top_k)
        _print_final(result)

    elif args.query:
        result = pipeline.query(
            question=args.query,
            mode=args.mode,
            top_k=args.top_k,
            doc_filter=args.doc_filter,
        )
        _print_final_single(result)

    else:
        # Default: run two research queries
        console.print("\n[dim]No query specified. Running default analysis...[/dim]\n")

        r1 = pipeline.query(
            question="platform architecture with plugins, knowledge database, and multi-agent system",
            mode="analyze", top_k=args.top_k,
        )
        r2 = pipeline.query(
            question="business model licensing pricing team upgrade from single user to enterprise",
            mode="summarize", top_k=args.top_k,
        )

        console.print(Panel(
            f"[bold]Pipeline Complete[/bold]\n\n"
            f"Reports generated: [bold]2[/bold]\n"
            f"  → {r1.get('exported', 'N/A')}\n"
            f"  → {r2.get('exported', 'N/A')}",
            border_style="green",
        ))


def _print_final(result: dict):
    exported = result.get("individual_reports", [])
    master = result.get("master_report", "")
    console.print(Panel(
        f"[bold]God Mode Complete[/bold]\n\n"
        f"Documents: [bold]{result.get('documents', '?')}[/bold]\n"
        f"Chunks: [bold]{result.get('chunks', '?')}[/bold]\n"
        f"Reports: [bold]{len(exported) + 1}[/bold]\n"
        f"Master: {master}",
        border_style="yellow",
    ))


def _print_final_single(result: dict):
    console.print(Panel(
        f"[bold]Analysis Complete[/bold]\n\n"
        f"Query: {result.get('query', '')[:60]}\n"
        f"Mode: [bold]{result.get('mode', '')}[/bold]\n"
        f"Passages used: [bold]{result.get('search_results', 0)}[/bold]\n"
        f"Exported: {result.get('exported', 'N/A')}",
        border_style="green",
    ))


if __name__ == "__main__":
    main()
