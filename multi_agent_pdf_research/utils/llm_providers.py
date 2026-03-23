"""
LLM Provider abstraction — supports OpenRouter, Gemini, OpenAI, and Ollama.
"""

import os
import json
import re
from typing import Optional
from rich.console import Console

console = Console()

# Mode-specific prompt templates
PROMPTS = {
    "analyze": (
        "You are a senior research analyst. Analyze the following context extracted "
        "from academic/technical PDFs and provide a structured analysis.\n\n"
        "QUERY: {query}\n\n"
        "CONTEXT:\n{context}\n\n"
        "Provide your analysis in this structure:\n"
        "## Key Findings\n(numbered list of 5-8 key findings)\n\n"
        "## Patterns & Themes\n(identify recurring patterns across the sources)\n\n"
        "## Critical Observations\n(what stands out, what's missing, contradictions)\n\n"
        "## Conclusions\n(synthesize findings into actionable conclusions)\n\n"
        "## Recommendations\n(3-5 actionable next steps)"
    ),
    "summarize": (
        "You are an expert at distilling complex information. Summarize the following "
        "context from research documents.\n\n"
        "QUERY: {query}\n\n"
        "CONTEXT:\n{context}\n\n"
        "Provide:\n"
        "## Executive Summary\n(2-3 paragraph overview)\n\n"
        "## Key Points\n(bulleted list of main takeaways)\n\n"
        "## Notable Details\n(important specifics worth highlighting)\n\n"
        "## Sources Referenced\n(which documents contributed most)"
    ),
    "compare": (
        "You are a comparative analysis expert. Compare and contrast the approaches, "
        "concepts, or solutions found in the following context.\n\n"
        "QUERY: {query}\n\n"
        "CONTEXT:\n{context}\n\n"
        "Provide:\n"
        "## Comparison Matrix\n"
        "(markdown table comparing aspects like: feasibility, scalability, complexity, "
        "cost, timeline)\n\n"
        "## Strengths & Weaknesses\n(for each approach)\n\n"
        "## Recommendation\n(which approach is best suited and why)"
    ),
    "develop": (
        "You are a technical architect and innovation strategist. Based on the following "
        "context, develop and expand the ideas presented.\n\n"
        "QUERY: {query}\n\n"
        "CONTEXT:\n{context}\n\n"
        "Provide:\n"
        "## Core Idea\n(refined statement of the concept)\n\n"
        "## Key Components\n(break down into implementable parts)\n\n"
        "## Implementation Roadmap\n(phased steps with milestones)\n\n"
        "## Technical Considerations\n(architecture, stack, dependencies)\n\n"
        "## Challenges & Mitigations\n(risks and how to handle them)"
    ),
}


def build_prompt(query: str, context_chunks: list, mode: str = "analyze") -> str:
    """Build a mode-specific prompt with context."""
    template = PROMPTS.get(mode, PROMPTS["analyze"])

    # Format context from chunks
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        doc_name = getattr(chunk, "doc_name", "") or getattr(chunk, "document", {})
        page = getattr(chunk, "page_num", "?")
        text = getattr(chunk, "text", str(chunk))
        context_parts.append(f"[Source {i} | {doc_name} p.{page}]\n{text}")

    context_str = "\n\n---\n\n".join(context_parts)
    return template.format(query=query, context=context_str)


def call_llm(
    prompt: str,
    provider: str = "none",
    model_name: str = None,
    temperature: float = 0.3,
    max_tokens: int = 4000,
) -> str:
    """
    Call an LLM provider. Supports:
    - openrouter: 100+ models via OpenRouter API
    - gemini: Google Gemini (free tier)
    - openai: OpenAI GPT models
    - ollama: Local Ollama models
    - none: Extractive fallback (no API needed)
    """
    provider = provider.lower()

    if provider == "none":
        return _extractive_fallback(prompt)

    elif provider == "openrouter":
        return _call_openrouter(prompt, model_name, temperature, max_tokens)

    elif provider == "gemini":
        return _call_gemini(prompt, model_name, temperature, max_tokens)

    elif provider == "openai":
        return _call_openai(prompt, model_name, temperature, max_tokens)

    elif provider == "ollama":
        return _call_ollama(prompt, model_name, temperature, max_tokens)

    else:
        console.print(f"[yellow]Unknown provider '{provider}', using extractive fallback[/yellow]")
        return _extractive_fallback(prompt)


def _call_openrouter(prompt, model_name, temperature, max_tokens):
    """Call OpenRouter API."""
    import urllib.request

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        console.print("[yellow]OPENROUTER_API_KEY not set, using extractive fallback[/yellow]")
        return _extractive_fallback(prompt)

    model = model_name or "anthropic/claude-3.5-sonnet"
    url = "https://openrouter.ai/api/v1/chat/completions"

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()

    req = urllib.request.Request(url, data=payload, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://multi-agent-pdf-research.local",
    })

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        console.print(f"[red]OpenRouter error: {e}[/red]")
        return _extractive_fallback(prompt)


def _call_gemini(prompt, model_name, temperature, max_tokens):
    """Call Google Gemini API."""
    import urllib.request

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        console.print("[yellow]GEMINI_API_KEY not set, using extractive fallback[/yellow]")
        return _extractive_fallback(prompt)

    model = model_name or "gemini-2.0-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }).encode()

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        console.print(f"[red]Gemini error: {e}[/red]")
        return _extractive_fallback(prompt)


def _call_openai(prompt, model_name, temperature, max_tokens):
    """Call OpenAI API."""
    import urllib.request

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        console.print("[yellow]OPENAI_API_KEY not set, using extractive fallback[/yellow]")
        return _extractive_fallback(prompt)

    model = model_name or "gpt-4o-mini"
    url = "https://api.openai.com/v1/chat/completions"

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()

    req = urllib.request.Request(url, data=payload, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
    except Exception as e:
        console.print(f"[red]OpenAI error: {e}[/red]")
        return _extractive_fallback(prompt)


def _call_ollama(prompt, model_name, temperature, max_tokens):
    """Call local Ollama server."""
    import urllib.request

    model = model_name or "llama3.2"
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    url = f"{base_url}/api/generate"

    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }).encode()

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read())
            return data.get("response", "")
    except Exception as e:
        console.print(f"[red]Ollama error: {e}. Is Ollama running?[/red]")
        return _extractive_fallback(prompt)


def _extractive_fallback(prompt: str) -> str:
    """
    Extractive analysis fallback when no LLM is available.
    Parses the context from the prompt and produces a structured summary.
    """
    # Extract context section from prompt
    context_match = re.search(r"CONTEXT:\n(.+?)(?:\n\nProvide|\Z)", prompt, re.DOTALL)
    if not context_match:
        return "No context available for analysis."

    context = context_match.group(1)
    sources = context.split("\n\n---\n\n")

    # Extract query
    query_match = re.search(r"QUERY: (.+?)(?:\n|$)", prompt)
    query = query_match.group(1) if query_match else "General Analysis"

    # Build extractive summary
    lines = []
    lines.append(f"## Extractive Analysis: {query}")
    lines.append(f"*Based on {len(sources)} retrieved passages (no LLM — extractive mode)*\n")

    # Key sentences extraction
    all_sentences = []
    for src in sources:
        sents = re.split(r'(?<=[.!?])\s+', src)
        for s in sents:
            s = s.strip()
            if len(s.split()) >= 8 and not s.startswith("[Source"):
                all_sentences.append(s)

    lines.append("## Key Findings")
    seen = set()
    count = 0
    for s in all_sentences:
        key = s[:60].lower()
        if key not in seen and count < 8:
            lines.append(f"{count + 1}. {s}")
            seen.add(key)
            count += 1

    # Source coverage
    lines.append("\n## Sources Referenced")
    source_names = re.findall(r"\[Source \d+ \| (.+?)\]", context)
    for name in dict.fromkeys(source_names):  # deduplicate, preserve order
        lines.append(f"- {name}")

    # Word frequency analysis
    words = re.findall(r'\b[a-zA-Z]{4,}\b', context.lower())
    freq = {}
    stopwords = {"that", "this", "with", "from", "have", "they", "been", "will",
                 "their", "which", "when", "what", "your", "into", "also", "each",
                 "about", "more", "than", "only", "other", "were", "would", "should",
                 "could", "does", "very", "just"}
    for w in words:
        if w not in stopwords:
            freq[w] = freq.get(w, 0) + 1
    top_terms = sorted(freq.items(), key=lambda x: -x[1])[:15]

    lines.append("\n## Dominant Themes")
    for term, count in top_terms:
        lines.append(f"- **{term}** (mentioned {count}x)")

    lines.append("\n## Recommendations")
    lines.append("- Configure an LLM provider (OpenRouter, Gemini, OpenAI, or Ollama) for deeper AI-powered analysis")
    lines.append("- Use `--provider openrouter` or set OPENROUTER_API_KEY in .env for 100+ model access")
    lines.append("- Use `--provider ollama` for fully offline, privacy-first analysis")

    return "\n".join(lines)
