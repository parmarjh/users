# Multi-Agent Knowledge Database Platform (MAKDB)

[![Status: Production](https://img.shields.io/badge/Status-Operational-brightgreen?style=for-the-badge)]()
[![Engine: 3-Agent Matrix](https://img.shields.io/badge/Engine-3--Agent_Matrix-blue?style=for-the-badge)]()
[![Sovereignty: 100% Local](https://img.shields.io/badge/Sovereignty-100%25_Local-orange?style=for-the-badge)]()

![Multi-Agent Architecture Vision](./architecture_vision.png)

## ⚡ Overview
The **Multi-Agent Knowledge Database Platform (MAKDB)** is a professional, modular, and open-source system for intelligent document management. It features a triple-agent pipeline designed to extract, index, and analyze vast amounts of data without surrendering sovereignty to the cloud.

The core design principle is **"Zero Knowledge Loss"** — every document in your database is processed across its entire context, avoiding the shallow analysis found in generic AI tools.

---

## 🔬 The 3-Agent Algorithm

MAKDB operates using a sequential, multi-agent pipeline:

### 1. 📚 The Librarian (Data Manager)
*   **Role**: Scanning, Extraction, and Indexing.
*   **Process**: Uses `PyMuPDF` to parse PDFs, extracts raw text, and structures it into metadata tables.
*   **Technique**: Implements smart chunking with configurable overlap to ensure semantic continuity.

### 2. 🔍 The Researcher (Extraction Agent)
*   **Role**: Semantic Search and Retrieval.
*   **Process**: Converts text chunks into 384-dimensional vectors using `sentence-transformers`.
*   **Technique**: Persistent storage in a **FAISS** vector index. When a query is made, it computes cosine similarity to find the most relevant context across millions of entries.

### 3. 🧠 The Analyst (Insight Agent)
*   **Role**: Analysis, Summarization, and Gap Detection.
*   **Process**: Takes the Researcher's findings and synthesizes them using LLMs (Gemini, OpenRouter, or Local LLaMA/Ollama).
*   **Technique**: Operates in four distinct modes: **Analyze**, **Summarize**, **Compare**, and **Develop**.

---

## ⚡ Feature: GOD MODE

**GOD MODE** is the platform's high-throughput execution phase. It activates a global research sweep that:
1.  Forces a complete re-ingest of all documents in the `uploads/` directory.
2.  Generates a **Global Master Report** that synthesizes multiple research angles simultaneously.
3.  Acts as an automated intelligence matrix for mass-scaling knowledge across teams.

---

## 🚀 Deployment & Setup

### Requirements
*   **Python 3.10+**
*   **Dependencies**: `flask`, `flask-cors`, `faiss-cpu`, `sentence-transformers`, `sqlalchemy`, `rich`

### Installation
```powershell
# Clone the repository
git clone git@github.com:parmarjh/users.git
cd users

# Install dependencies
pip install -r requirements.txt
```

### Running the Dashboard
The platform includes a gorgeous web dashboard built with Vanilla HTML/JS and a Flask backend.
```powershell
python app.py
```
*   **Dashboard URL**: `http://localhost:5000`
*   **Interactive Terminal**: `python multi_agent_pdf_research/main.py --interactive`

---

## ⚙️ Model Configuration
The system is provider-agnostic. You can configure your model choice in `.env` or via CLI:
*   **Embeddings**: `all-MiniLM-L6-v2` (Local, High Speed)
*   **Generation**: 
    *   **Cloud**: OpenRouter, Gemini (Default), OpenAI
    *   **Local**: Ollama (LLaMA 3.2, Orca, Falcon)

---

## 🏛️ License & Research
This platform is released as part of the **Multi-Agent Research & Analysis Report 2026**. Dedicated to data sovereignty and the pursuit of open-source knowledge management.

*For inquiries about the N×N Matrix Enterprise License, see section 02 of the Research Report.*
