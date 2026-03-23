"""
Pipeline — Orchestrates the 3-agent workflow with God Mode and REPL.
"""

import os
from typing import List, Optional
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .agents.librarian import LibrarianAgent
from .agents.researcher import ResearcherAgent
from .agents.analyst import AnalystAgent
from .db.models import AgentConfig, init_db

console = Console()


class MultiAgentPipeline:
    """
    Orchestrates the 3-agent PDF research pipeline:

    📚 Librarian  → Scan → Extract → Index → Chunk
    🔍 Researcher → Embed → Store → Search → Retrieve
    🧠 Analyst    → Analyze → Summarize → Compare → Report

    Supports:
    - Single query mode
    - God Mode (mass ingest + global master report)
    - Interactive REPL
    - 4 analysis modes
    - Multi-LLM backends
    """

    def __init__(
        self,
        pdf_dir: str = "./papers",
        data_dir: str = "data",
        report_dir: str = "reports",
        db_url: str = None,
        model_name: str = "all-MiniLM-L6-v2",
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        llm_provider: str = "none",
        llm_model: str = None,
    ):
        self.pdf_dir = pdf_dir
        self.data_dir = data_dir
        self.report_dir = report_dir
        self.llm_provider = llm_provider
        self.llm_model = llm_model

        # Resolve DB URL
        if db_url is None:
            os.makedirs(data_dir, exist_ok=True)
            db_url = f"sqlite:///{os.path.join(data_dir, 'research.db')}"

        # Initialize agents
        self.librarian = LibrarianAgent(
            db_url=db_url,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.researcher = ResearcherAgent(
            model_name=model_name,
            index_dir=data_dir,
        )
        self.analyst = AnalystAgent(
            llm_provider=llm_provider,
            model_name=llm_model,
            db_url=db_url,
        )

        self._chunks = None
        self._indexed = False

        # Register agents in DB
        self._register_agents(db_url)

    def _register_agents(self, db_url: str):
        """Register agents in the Agent Setup Table."""
        try:
            Session = init_db(db_url)
            session = Session()
            agents = [
                ("The Librarian", "librarian", "Data Manager — Scan, Extract, Index, Chunk"),
                ("The Researcher", "researcher", "Extraction Agent — Embed, Store, Search, Retrieve"),
                ("The Analyst", "analyst", "Insight Agent — Analyze, Summarize, Compare, Develop"),
            ]
            for name, atype, desc in agents:
                existing = session.query(AgentConfig).filter_by(agent_name=name).first()
                if not existing:
                    session.add(AgentConfig(
                        agent_name=name, agent_type=atype,
                        description=desc, is_active=True,
                        config={"provider": self.llm_provider, "model": self.llm_model},
                    ))
            session.commit()
            session.close()
        except Exception:
            pass

    def display_agent_table(self):
        """Display the Agent Setup Table."""
        table = Table(title="⚡ Agent Setup Table", border_style="bold", show_lines=True)
        table.add_column("Agent", style="bold")
        table.add_column("Type", style="cyan")
        table.add_column("Role", style="dim")
        table.add_column("Status", style="green")
        table.add_column("Technology")

        table.add_row("📚 The Librarian", "Data Manager",
                       "Scan → Extract → Index → Chunk",
                       "Active", "PyMuPDF · SQLAlchemy · SQLite")
        table.add_row("🔍 The Researcher", "Extraction Agent",
                       "Embed → Store → Search → Retrieve",
                       "Active", "Sentence Transformers · FAISS")
        table.add_row("🧠 The Analyst", "Insight Agent",
                       "Analyze → Summarize → Compare → Develop",
                       "Active", f"{self.llm_provider or 'extractive'}")
        console.print(table)

    def ingest(self, force: bool = False) -> dict:
        """Run Agent 1 (Librarian) + Agent 2 (Researcher) to index all PDFs."""
        # Check for cached index
        idx_path = os.path.join(self.data_dir, "vectors.faiss")
        if not force and os.path.exists(idx_path):
            console.print("\n  [dim]Cached index found, loading...[/dim]")
            self.researcher._load_index()
            # Load chunks from librarian
            lib_result = self.librarian.execute(self.pdf_dir)
            self._chunks = lib_result.get("chunks", [])
            self._indexed = True
            return {"status": "loaded", "chunks": len(self.researcher.chunk_map)}

        # Agent 1: Librarian
        lib_result = self.librarian.execute(self.pdf_dir, force_reindex=force)
        self._chunks = lib_result.get("chunks", [])

        if not self._chunks:
            return {"status": "error", "message": "No chunks extracted"}

        # Agent 2: Researcher — chunks are already plain dicts
        res_result = self.researcher.execute(self._chunks)
        self._indexed = True

        return {
            "status": "success",
            "documents": lib_result.get("documents", 0),
            "chunks": len(self._chunks),
            "vectors": res_result.get("vectors", 0),
        }

    def query(
        self,
        question: str,
        mode: str = "analyze",
        top_k: int = 12,
        doc_filter: str = None,
        display: bool = True,
        export: bool = True,
    ) -> dict:
        """
        Full pipeline: ingest → search → analyze.

        Args:
            question: Research question
            mode: analyze | summarize | compare | develop
            top_k: Number of passages to retrieve
            doc_filter: Optional document name filter
            display: Print results to console
            export: Save report to file

        Returns:
            dict with result text and metadata
        """
        # Ensure indexed
        if not self._indexed:
            self.ingest()

        # Agent 2: Search
        results = self.researcher.retrieve(question, top_k=top_k, doc_filter=doc_filter)

        if display:
            self.researcher.display_results(results)

        # Agent 3: Analyze
        analysis = self.analyst.execute(question, results, mode=mode)

        if display:
            self.analyst.display_result(analysis)

        # Export
        exported = None
        if export:
            exported = self.analyst.export_result(
                analysis, output_dir=self.report_dir, query=question, mode=mode
            )

        return {
            "query": question,
            "mode": mode,
            "search_results": len(results),
            "analysis": analysis,
            "exported": exported,
        }

    def god_mode(self, queries: List[str] = None, top_k: int = 15) -> dict:
        """
        God Mode — mass ingest all PDFs and generate a global master report
        covering multiple research angles.
        """
        console.print(Panel(
            "[bold]⚡ GOD MODE ACTIVATED[/bold]\n"
            "[dim]Mass-ingest entire directory + generate global master report[/dim]",
            border_style="bold yellow",
        ))

        # Force re-ingest
        ingest_result = self.ingest(force=True)

        if ingest_result.get("status") != "success":
            console.print("[red]Ingestion failed.[/red]")
            return ingest_result

        # Default research queries if none provided
        if not queries:
            queries = [
                "What is the overall system architecture and how do components interact?",
                "What are the key technical decisions and technology choices?",
                "What is the business model, licensing, and scaling strategy?",
                "What roles, permissions, and access control mechanisms exist?",
                "How does the multi-agent system work and what does each agent do?",
            ]

        console.print(f"\n  Running [bold]{len(queries)}[/bold] research queries...\n")

        all_results = []
        for i, q in enumerate(queries, 1):
            console.print(f"  [{i}/{len(queries)}] {q[:60]}...")
            result = self.query(q, mode="analyze", top_k=top_k, display=False, export=True)
            all_results.append(result)

        # Build master summary
        master_text = "# Global Master Report\n\n"
        master_text += f"*Generated from {ingest_result.get('documents', '?')} documents, "
        master_text += f"{ingest_result.get('chunks', '?')} chunks*\n\n"

        for i, (q, res) in enumerate(zip(queries, all_results), 1):
            master_text += f"---\n\n## Query {i}: {q}\n\n"
            master_text += res["analysis"] + "\n\n"

        # Export master report
        master_path = self.analyst.export_result(
            master_text, output_dir=self.report_dir,
            query="God Mode — Global Analysis", mode="god_mode"
        )

        console.print(Panel(
            f"[bold]⚡ God Mode Complete[/bold]\n\n"
            f"Documents: [bold]{ingest_result.get('documents', '?')}[/bold]\n"
            f"Chunks: [bold]{ingest_result.get('chunks', '?')}[/bold]\n"
            f"Queries: [bold]{len(queries)}[/bold]\n"
            f"Reports: [bold]{len(all_results) + 1}[/bold]",
            border_style="yellow",
        ))

        return {
            "status": "success",
            "documents": ingest_result.get("documents"),
            "chunks": ingest_result.get("chunks"),
            "queries": len(queries),
            "master_report": master_path,
            "individual_reports": [r["exported"] for r in all_results if r.get("exported")],
        }

    def interactive(self):
        """
        Interactive REPL — type queries directly, switch modes, get instant results.
        """
        console.print(Panel(
            "[bold]🔌 Interactive Mode[/bold]\n\n"
            "[dim]Commands:[/dim]\n"
            "  [cyan]<query>[/cyan]              Search & analyze (default mode)\n"
            "  [cyan]/mode <m>[/cyan]           Switch mode (analyze|summarize|compare|develop)\n"
            "  [cyan]/search <query>[/cyan]     Search only (no analysis)\n"
            "  [cyan]/god[/cyan]                Run God Mode\n"
            "  [cyan]/agents[/cyan]             Show agent setup table\n"
            "  [cyan]/stats[/cyan]              Show index statistics\n"
            "  [cyan]/quit[/cyan]               Exit",
            border_style="bold",
        ))

        # Ensure indexed
        if not self._indexed:
            self.ingest()

        current_mode = "analyze"

        while True:
            try:
                user_input = input(f"\n[{current_mode}] > ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Exiting...[/dim]")
                break

            if not user_input:
                continue

            if user_input.lower() in ("/quit", "/exit", "/q"):
                console.print("[dim]Goodbye.[/dim]")
                break

            elif user_input.lower().startswith("/mode"):
                parts = user_input.split(maxsplit=1)
                if len(parts) > 1 and parts[1] in self.analyst.MODES:
                    current_mode = parts[1]
                    console.print(f"  Mode switched to: [bold]{current_mode}[/bold]")
                else:
                    console.print(f"  Available modes: {', '.join(self.analyst.MODES)}")

            elif user_input.lower().startswith("/search"):
                q = user_input[7:].strip()
                if q:
                    results = self.researcher.retrieve(q, top_k=10)
                    self.researcher.display_results(results)

            elif user_input.lower() == "/god":
                self.god_mode()

            elif user_input.lower() == "/agents":
                self.display_agent_table()

            elif user_input.lower() == "/stats":
                nvecs = self.researcher.index.ntotal if self.researcher.index else 0
                nchunks = len(self.researcher.chunk_map)
                console.print(f"  Vectors: {nvecs} | Chunks: {nchunks} | Mode: {current_mode} | Provider: {self.llm_provider}")

            else:
                self.query(user_input, mode=current_mode)
