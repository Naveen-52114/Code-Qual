"""
CODE QUAL v4.0 — Hybrid AI Multi-Agent FastAPI Backend
Powered by LangGraph (Orchestrator, Security, Quality, Performance, Remediation, PR Summary),
local Ollama LLM integration (with hybrid fallback), and FAISS RAG conversational assistant.
Run: python main.py  ->  http://localhost:4000
"""

import json
import logging
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from agents import AutoFixer, check_external_tools, detect_language
from langgraph_agents import LangGraphCoordinator
from llm_client import OllamaClient
from rag_assistant import RAGCodeAssistant

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("codequal.api")

BASE_DIR = Path(__file__).parent
HIST_FILE = BASE_DIR / "history.json"
HTML_FILE = BASE_DIR / "index.html"

llm_client = OllamaClient()
coordinator = LangGraphCoordinator(llm=llm_client)
rag_assistant = RAGCodeAssistant(llm=llm_client)


def load_history() -> list:
    if HIST_FILE.exists():
        try:
            return json.loads(HIST_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to load history.json: %s", exc)
    return []


def save_history(records: list) -> None:
    try:
        HIST_FILE.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.error("Failed to save history.json: %s", exc)


app = FastAPI(title="CODE QUAL v4.0", version="4.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class AnalyzeRequest(BaseModel):
    code: str
    language: str = "auto"
    filename: Optional[str] = None
    save_history: bool = True


class FixRequest(BaseModel):
    code: str
    language: str = "auto"
    filename: Optional[str] = None


class RagChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    analysis_id: Optional[str] = None
    page_context: Optional[dict] = None
    code: Optional[str] = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "port": 4000,
        "version": "4.0",
        "architecture": "langgraph-hybrid-ai",
        "tools": check_external_tools(),
        "llm": llm_client.check_health(),
        "rag_documents": rag_assistant.index.ntotal,
    }


@app.get("/llm/status")
def llm_status():
    return llm_client.check_health()


@app.get("/rag/status")
def rag_status():
    return {
        "vector_store": "FAISS",
        "indexed_documents": rag_assistant.index.ntotal,
        "analyses_indexed": len(rag_assistant.analysis_docs),
        "active_sessions": len(rag_assistant.sessions),
    }


@app.post("/rag/new-session")
def rag_new_session():
    return {"session_id": rag_assistant.new_session()}


@app.post("/rag/chat")
def rag_chat(req: RagChatRequest):
    q = req.question.strip()
    if not q:
        return JSONResponse({"error": "question is empty"}, status_code=400)
    if len(q) > 2000:
        return JSONResponse({"error": "question exceeds 2000 character limit"}, status_code=400)
    try:
        return rag_assistant.ask(
            q,
            session_id=req.session_id,
            analysis_id=req.analysis_id,
            page_context=req.page_context,
            code=req.code,
        )
    except Exception as exc:
        logger.exception("RAG chat error")
        return JSONResponse({"error": f"RAG chat failed: {exc}"}, status_code=500)


@app.post("/detect-language")
def api_detect_language(req: FixRequest):
    lang, conf, reason = detect_language(req.code, req.filename)
    return {"language": lang, "confidence": conf, "reason": reason}


@app.post("/autofix")
def api_autofix(req: FixRequest):
    if not req.code.strip():
        return JSONResponse({"error": "code is empty"}, status_code=400)
    lang = req.language.lower()
    if lang == "auto":
        lang, _, _ = detect_language(req.code, req.filename)
    if lang not in ("python", "java"):
        return JSONResponse({"error": "language must be python, java, or auto"}, status_code=400)
    res = AutoFixer.fix(req.code, lang)
    res["language"] = lang
    return res


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    lang = req.language.lower()
    if lang not in ("python", "java", "auto"):
        return JSONResponse({"error": "language must be python, java, or auto"}, status_code=400)
    if not req.code.strip():
        return JSONResponse({"error": "code is empty"}, status_code=400)

    try:
        result = coordinator.run(req.code, lang, req.filename)
        if req.filename:
            result["filename"] = req.filename

        # Index code + findings into FAISS RAG assistant
        indexed_chunks = rag_assistant.index_analysis(result, req.code)
        result["rag_indexed_chunks"] = indexed_chunks

        if req.save_history:
            history = load_history()
            record = {
                k: result[k]
                for k in (
                    "id", "timestamp", "language", "code_lines", "elapsed_ms",
                    "final_score", "grade", "analysis_status", "stats",
                )
            }
            if req.filename:
                record["filename"] = req.filename
            history.insert(0, record)
            save_history(history[:50])

        logger.info(
            "Analysis %s (%s, %d lines) -> score %.1f, %d issues in %dms",
            result["id"], result["language"], result["code_lines"],
            result["final_score"], result["stats"]["total"], result["elapsed_ms"],
        )
        return result
    except Exception as exc:
        logger.exception("Analysis failed")
        return JSONResponse({"error": f"Analysis failed: {exc}"}, status_code=500)


@app.get("/history")
def get_history():
    return load_history()


@app.delete("/history/{record_id}")
def delete_history(record_id: str):
    history = [h for h in load_history() if h.get("id") != record_id]
    save_history(history)
    return {"deleted": record_id}


@app.delete("/history")
def clear_history():
    save_history([])
    return {"cleared": True}


@app.get("/stats")
def get_stats():
    history = load_history()
    if not history:
        return {"total_analyses": 0}
    scores = [h["final_score"] for h in history]
    return {
        "total_analyses": len(history),
        "avg_score": round(sum(scores) / len(scores), 1),
        "best_score": max(scores),
        "worst_score": min(scores),
        "python_count": sum(1 for h in history if h["language"] == "python"),
        "java_count": sum(1 for h in history if h["language"] == "java"),
        "total_issues": sum(h["stats"]["total"] for h in history),
        "total_critical": sum(h["stats"]["critical"] for h in history),
    }


@app.get("/", response_class=HTMLResponse)
def index():
    if HTML_FILE.exists():
        return HTMLResponse(HTML_FILE.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>index.html not found</h1>", status_code=500)


if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  CODE QUAL v4.0 — LangGraph Hybrid AI Analyzer")
    print("  http://localhost:4000")
    print("=" * 55 + "\n")
    uvicorn.run("main:app", host="0.0.0.0", port=4000, reload=False)
