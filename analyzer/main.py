"""
CODE QUAL v3.0 — FastAPI Backend
Uses CoordinatorAgent (parallel Syntax, Quality, Security agents) + AutoFixer.
Run: python main.py  ->  http://localhost:4000
"""

import json
from pathlib import Path
from typing import Optional
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from agents import CoordinatorAgent, AutoFixer, detect_language, check_external_tools

BASE_DIR = Path(__file__).parent
HIST_FILE = BASE_DIR / "history.json"
HTML_FILE = BASE_DIR / "index.html"

coordinator = CoordinatorAgent()


def load_history() -> list:
    if HIST_FILE.exists():
        try:
            return json.loads(HIST_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def save_history(records: list) -> None:
    HIST_FILE.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


app = FastAPI(title="CODE QUAL", version="3.0")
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


@app.get("/health")
def health():
    return {"status": "ok", "port": 4000, "version": "3.0", "tools": check_external_tools()}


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

    result = coordinator.run(req.code, lang, req.filename)
    if req.filename:
        result["filename"] = req.filename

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

    return result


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
    print("  CODE QUAL v3.0 — Multi-Agent Analyzer")
    print("  http://localhost:4000")
    print("=" * 55 + "\n")
    uvicorn.run("main:app", host="0.0.0.0", port=4000, reload=False)
