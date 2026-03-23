# Multi-Agent PDF Research Dashboard v2.0
# Web server to run the pipeline with a gorgeous UI base

import os
import sys
import json
import threading
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS

# Add root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from multi_agent_pdf_research.pipeline import MultiAgentPipeline

app = Flask(__name__)
CORS(app)

# --- CONFIG ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IS_VERCEL = 'VERCEL' in os.environ

PROJECT_DIR = os.path.join(BASE_DIR, "multi_agent_pdf_research")

# Vercel has a read-only filesystem except for /tmp
if IS_VERCEL:
    TMP_ROOT = "/tmp"
    DATA_DIR = os.path.join(TMP_ROOT, "data")
    REPORT_DIR = os.path.join(TMP_ROOT, "reports")
    PDF_DIR = os.path.join(TMP_ROOT, "uploads")
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(PDF_DIR, exist_ok=True)
else:
    PDF_DIR = os.path.join(BASE_DIR, "uploads") 
    DATA_DIR = os.path.join(PROJECT_DIR, "data")
    REPORT_DIR = os.path.join(PROJECT_DIR, "reports")

# Initialize pipeline (global)
pipeline = MultiAgentPipeline(
    pdf_dir=PDF_DIR,
    data_dir=DATA_DIR,
    report_dir=REPORT_DIR,
    llm_provider="gemini", # Default fallback
)

@app.route("/")
def index():
    """Serve the gorgeous research report as the dashboard."""
    return render_template("index.html")

@app.route("/api/stats")
def stats():
    """Get index statistics."""
    nvecs = pipeline.researcher.index.ntotal if pipeline.researcher.index else 0
    nchunks = len(pipeline.researcher.chunk_map)
    return jsonify({
        "vectors": nvecs,
        "chunks": nchunks,
        "indexed": pipeline._indexed,
        "documents": len(os.listdir(PDF_DIR)) if os.path.exists(PDF_DIR) else 0,
    })

@app.route("/api/reports")
def list_reports():
    """List generated markdown reports."""
    if not os.path.exists(REPORT_DIR):
        return jsonify([])
    files = [f for f in os.listdir(REPORT_DIR) if f.endswith(".md")]
    files.sort(key=lambda x: os.path.getmtime(os.path.join(REPORT_DIR, x)), reverse=True)
    return jsonify(files)

@app.route("/api/report/<filename>")
def get_report(filename):
    """Serve a specific report content."""
    return send_from_directory(REPORT_DIR, filename)

@app.route("/api/run", methods=["POST"])
def run_query():
    """Run a specific research query."""
    data = request.json
    query = data.get("query", "Summarize the system architecture")
    mode = data.get("mode", "analyze")
    
    try:
        result = pipeline.query(
            question=query,
            mode=mode,
            display=False,
            export=True
        )
        return jsonify({
            "status": "success",
            "result": result
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route("/api/god-mode", methods=["POST"])
def run_god_mode():
    """Run full God Mode ingestion and reporting."""
    try:
        result = pipeline.god_mode()
        return jsonify({
            "status": "success",
            "result": result
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

if __name__ == "__main__":
    # Ensure directories exist
    os.makedirs(PDF_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    
    print(f"--- Multi-Agent Research Dashboard Starting ---")
    print(f"Data Dir: {DATA_DIR}")
    print(f"PDF Dir: {PDF_DIR}")
    print(f"Running on http://localhost:5000")
    
    app.run(host="0.0.0.0", port=5000, debug=True)
