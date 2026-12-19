"""
CODE QUAL v4.0 — Application-Specific RAG Assistant (FAISS + Local Ollama)
Indexes:
  1. Application documentation (README.md), feature descriptions, workflows, and FAQs
  2. Built-in Python & Java security, quality, and performance best-practice knowledge base
  3. Redacted submitted code chunks + multi-agent findings + remediation guidance
Maintains isolated per-session conversation history and masks sensitive secrets.
"""

import hashlib
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from llm_client import OllamaClient

logger = logging.getLogger("codequal.rag")

EMBED_DIM = 256
MAX_SESSIONS = 100
MAX_HISTORY_TURNS = 6
MAX_QUESTION_LEN = 2000

KNOWLEDGE_BASE: List[Dict[str, str]] = [
    {
        "source": "App-Overview",
        "text": (
            "CODE QUAL v4.0 is a LangGraph Hybrid AI Multi-Agent Code Review & Security Analyzer for Python and Java. "
            "It orchestrates 7 specialized nodes: Orchestrator Agent, Security Analysis Agent, Code Quality Agent, "
            "Performance Analysis Agent, Validation & Scoring Node, Remediation Agent, Recommendation Agent, and PR Summary Agent."
        ),
    },
    {
        "source": "App-Features",
        "text": (
            "CODE QUAL Pages & Features: "
            "1) Analyzer page: paste or upload .py/.java files, auto-detect language, view line-highlighted editor, "
            "Score Cards, Security/Quality/Performance/PR Bar Graphs, Agent Cards, Prioritized Recommendations, PR Gate Decision, "
            "Findings Table with click-to-jump line navigation, Export JSON, Copy Markdown, and Print/PDF Report. "
            "2) Dashboard page: total analyses, average/best/worst scores, score history chart, and severity breakdown chart. "
            "3) History page: stores up to 50 recent analyses in history.json with export and delete controls. "
            "4) Settings page: toggle language auto-detection, history saving, and inspect Ollama LLM and CLI tool availability."
        ),
    },
    {
        "source": "App-Workflow-Scoring",
        "text": (
            "CODE QUAL Scoring & PR Gate Workflow: "
            "Weighted scores combine Syntax & Structure (25%), Security Analysis (30%), Code Quality (25%), and Performance (20%). "
            "Security Cap Rule: if any critical security vulnerability is found, the final score is capped at 59.0 so risks are never hidden. "
            "PR Gate Decisions: APPROVE (score >= 80, 0 criticals, <= 2 warnings), COMMENT (score 60-79 or > 2 warnings with 0 criticals), "
            "REQUEST_CHANGES (any critical vulnerability or score < 60). "
            "Fallback Mode: if Python AST parsing fails due to syntax errors, Quality Agent runs in regex fallback mode and caps score at 85.0."
        ),
    },
    {
        "source": "App-FAQ",
        "text": (
            "Frequently Asked Questions (FAQ): "
            "Q: Is uploaded code executed? A: No. CODE QUAL uses pure AST parsing, static pattern scanners, and FAISS/LLM reasoning; uploaded code is never executed. "
            "Q: Which languages are supported? A: Python and Java, with automatic language detection from file extension or syntax heuristics. "
            "Q: Why is my score capped at 59.0? A: At least one critical security vulnerability was detected; resolve critical issues to lift the cap and reach APPROVE (>= 80). "
            "Q: How does the AI Assistant work? A: It retrieves relevant application docs, FAQs, code findings, and current page context via FAISS and connects to local Ollama (llama3.2) via a secure backend API."
        ),
    },
    {
        "source": "App-API-Endpoints",
        "text": (
            "Backend API Endpoints: GET /health (system & LLM status), GET /llm/status (Ollama availability), "
            "GET /rag/status (FAISS index count), POST /rag/chat (session-aware RAG assistant), POST /rag/new-session (start fresh chat session), "
            "POST /analyze (run LangGraph multi-agent analysis), POST /detect-language, POST /autofix, GET/DELETE /history, GET /stats."
        ),
    },
    {
        "source": "OWASP-SQLi",
        "text": "SQL Injection Prevention (Python & Java): Never interpolate variables into SQL using f-strings, +, or String.format. In Python use parameterized queries cursor.execute('SELECT * FROM users WHERE id = ?', (uid,)). In Java use PreparedStatement ps = conn.prepareStatement('SELECT * FROM users WHERE id = ?'); ps.setString(1, uid).",
    },
    {
        "source": "OWASP-Secrets",
        "text": "Hardcoded Secrets & Credentials: Never store API keys, passwords, or tokens in source code. Use environment variables (os.getenv in Python, System.getenv in Java) or a dedicated secrets manager.",
    },
    {
        "source": "OWASP-CmdInjection",
        "text": "Command & Code Injection: Avoid eval(), exec(), os.system(), and subprocess with shell=True in Python, or Runtime.getRuntime().exec() in Java. Use ast.literal_eval() for data parsing and subprocess.run([...], shell=False) or ProcessBuilder with validated arguments.",
    },
    {
        "source": "OWASP-Deserialization",
        "text": "Unsafe Deserialization: pickle.load(), marshal.loads(), yaml.load() without SafeLoader, and Java ObjectInputStream can execute arbitrary code. Prefer JSON (json.loads / Jackson) or yaml.safe_load().",
    },
    {
        "source": "OWASP-Crypto",
        "text": "Weak Cryptography & Password Storage: MD5, SHA1, DES, RC4, and AES/ECB mode are insecure. Use bcrypt or argon2 for password hashing, SHA-256 for integrity digests, and AES-GCM for symmetric encryption.",
    },
    {
        "source": "Python-Quality-Perf",
        "text": "Python Quality & Performance Best Practices: Always open files with 'with open(...) as f:', handle I/O exceptions with try/except, avoid unused imports/variables, replace nested O(n^2) loops with dict/set lookups, and use ''.join(parts) instead of string += inside loops.",
    },
    {
        "source": "Java-Quality-Perf",
        "text": "Java Quality & Performance Best Practices: Always use try-with-resources for streams/connections, avoid empty catch blocks, use StringBuilder instead of + concatenation inside loops, and prefer ArrayList/HashMap over legacy synchronized Vector/Hashtable.",
    },
]

_SECRET_PATTERNS = [
    (re.compile(r'(?i)\b(api[_-]?key|secret|password|passwd|token|auth[_-]?token|private[_-]?key)\s*=\s*(["\'])([^"\']{4,})\2'), r'\1 = \2[REDACTED_SECRET]\2'),
    (re.compile(r'\b(sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{10,}|AKIA[0-9A-Z]{10,})\b'), '[REDACTED_TOKEN]'),
    (re.compile(r'(?i)(bearer\s+)[A-Za-z0-9._-]{10,}'), r'\1[REDACTED_TOKEN]'),
]


def redact_sensitive(text: str) -> str:
    """Mask hardcoded API keys, tokens, and passwords so sensitive user data is never exposed."""
    if not text:
        return ""
    masked = text
    for pat, repl in _SECRET_PATTERNS:
        masked = pat.sub(repl, masked)
    return masked


def sanitize_session_id(session_id: Optional[str]) -> str:
    """Validate client session_id or generate a fresh safe UUID."""
    if session_id and re.fullmatch(r'[A-Za-z0-9_-]{6,64}', session_id.strip()):
        return session_id.strip()
    return f"sess-{uuid.uuid4().hex[:12]}"


def _embed_text(text: str) -> np.ndarray:
    """Deterministic normalized character/word n-gram embedding for offline FAISS indexing."""
    vec = np.zeros(EMBED_DIM, dtype="float32")
    tokens = re.findall(r'[a-z0-9_]+', text.lower())
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % EMBED_DIM
        vec[idx] += 1.0
        for i in range(max(0, len(tok) - 2)):
            tri = tok[i : i + 3]
            t_idx = int(hashlib.md5(tri.encode("utf-8")).hexdigest(), 16) % EMBED_DIM
            vec[t_idx] += 0.35
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


class RAGCodeAssistant:
    """FAISS-backed application-specific assistant grounded in docs, workflows, FAQs, and page context."""

    def __init__(self, llm: Optional[OllamaClient] = None):
        self.llm = llm or OllamaClient()
        self.documents: List[Dict[str, Any]] = []
        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self.analysis_docs: Dict[str, List[Dict[str, Any]]] = {}
        self.sessions: Dict[str, List[Dict[str, str]]] = {}
        self._load_knowledge_base()

    def _load_knowledge_base(self) -> None:
        docs = list(KNOWLEDGE_BASE)
        readme_path = Path(__file__).parent / "README.md"
        if readme_path.exists():
            try:
                raw = readme_path.read_text(encoding="utf-8")
                sections = [s.strip() for s in re.split(r'\n---+\n|\n## ', raw) if s.strip()]
                for idx, sec in enumerate(sections[:8], 1):
                    docs.append({
                        "source": f"App-Doc-{idx}",
                        "text": sec[:900],
                    })
            except Exception as exc:
                logger.warning("Could not index README.md: %s", exc)
        self._add_docs(docs)

    def _add_docs(self, docs: List[Dict[str, Any]]) -> None:
        if not docs:
            return
        vecs = np.vstack([_embed_text(d["text"]) for d in docs])
        self.index.add(vecs)
        self.documents.extend(docs)

    def new_session(self) -> str:
        """Create and register a fresh conversation session ID."""
        sid = sanitize_session_id(None)
        if len(self.sessions) >= MAX_SESSIONS:
            oldest = next(iter(self.sessions))
            self.sessions.pop(oldest, None)
        self.sessions[sid] = []
        return sid

    def index_analysis(self, analysis: Dict[str, Any], code: str) -> int:
        """Index redacted analyzed code chunks, findings, and remediation into FAISS."""
        aid = analysis.get("id", "latest")
        docs: List[Dict[str, Any]] = []
        safe_code = redact_sensitive(code)

        lines = safe_code.split("\n")
        step = 12
        for start in range(0, max(1, len(lines)), step):
            chunk = "\n".join(f"L{idx+1}: {lines[idx]}" for idx in range(start, min(len(lines), start + 15)))
            if chunk.strip():
                docs.append({
                    "analysis_id": aid,
                    "source": f"Code L{start+1}-L{min(len(lines), start+15)}",
                    "text": chunk,
                })

        for iss in analysis.get("all_issues", []):
            docs.append({
                "analysis_id": aid,
                "source": f"Finding L{iss.get('line', 0)} ({iss.get('agent', '')})",
                "text": redact_sensitive(
                    f"[{iss.get('severity', '').upper()}] Line {iss.get('line', 0)}: "
                    f"{iss.get('message', '')} Explanation: {iss.get('explanation', '')} "
                    f"Fix: {iss.get('suggestion', '')} {iss.get('replacement', '')}"
                ),
            })

        rem = analysis.get("remediation", {})
        if rem.get("recommendations"):
            docs.append({
                "analysis_id": aid,
                "source": "Remediation Recommendations",
                "text": redact_sensitive(" ".join(rem["recommendations"])),
            })

        pr = analysis.get("pr_summary", {})
        if pr.get("executive_summary"):
            docs.append({
                "analysis_id": aid,
                "source": "PR Summary",
                "text": f"PR Decision: {pr.get('decision', '')} (Risk: {pr.get('risk_level', '')}). {pr.get('executive_summary', '')}",
            })

        self.analysis_docs[aid] = docs
        self._add_docs(docs)
        return len(docs)

    def retrieve(self, query: str, k: int = 5, analysis_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        q_vec = _embed_text(query).reshape(1, -1)
        search_k = min(self.index.ntotal, max(k * 4, 16))
        scores, indices = self.index.search(q_vec, search_k)

        results: List[Dict[str, Any]] = []
        for sc, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            doc_aid = doc.get("analysis_id")
            if analysis_id and doc_aid and doc_aid != analysis_id:
                continue
            results.append({
                "source": doc["source"],
                "text": doc["text"],
                "score": round(float(sc), 3),
            })
            if len(results) >= k:
                break
        return results

    def _format_page_context(self, page_context: Optional[Dict[str, Any]]) -> str:
        if not isinstance(page_context, dict) or not page_context:
            return "Current Page: Analyzer"
        allowed_keys = (
            "page", "language", "analysis_id", "final_score", "grade",
            "pr_decision", "risk_level", "stats", "agent_scores", "score_capped_reason",
        )
        safe_ctx = {k: page_context[k] for k in allowed_keys if k in page_context and page_context[k] is not None}
        return redact_sensitive(str(safe_ctx))

    def ask(
        self,
        question: str,
        session_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
        page_context: Optional[Dict[str, Any]] = None,
        code: Optional[str] = None,
    ) -> Dict[str, Any]:
        sid = sanitize_session_id(session_id)
        if sid not in self.sessions:
            if len(self.sessions) >= MAX_SESSIONS:
                oldest = next(iter(self.sessions))
                self.sessions.pop(oldest, None)
            self.sessions[sid] = []

        clean_q = redact_sensitive(question.strip()[:MAX_QUESTION_LEN])
        ctx_str = self._format_page_context(page_context)
        retrieval_query = f"{clean_q} {page_context.get('page', '') if isinstance(page_context, dict) else ''}".strip()
        retrieved = self.retrieve(retrieval_query, k=5, analysis_id=analysis_id)
        context_block = "\n\n".join(f"[{r['source']}] {r['text']}" for r in retrieved)

        history = self.sessions[sid][-MAX_HISTORY_TURNS:]
        history_block = "\n".join(f"{t['role'].upper()}: {t['content']}" for t in history)

        llm_used = False
        answer = None
        if self.llm.check_health().get("available"):
            sys_prompt = (
                "You are CODE QUAL Assistant, the dedicated AI assistant inside the CODE QUAL v4.0 application. "
                "Answer ONLY questions relevant to CODE QUAL features, workflows, FAQs, code security, quality, performance, "
                "and PR review improvements using the retrieved context and current page context. "
                "Never modify application state, never execute code, and never reveal secrets, passwords, API keys, or sensitive user data. "
                "Keep answers concise, practical, and clearly structured."
            )
            parts = [
                f"Current Page Context:\n{ctx_str}",
                f"Retrieved Knowledge & Analysis Context:\n{context_block}",
            ]
            if history_block:
                parts.append(f"Recent Session History ({sid}):\n{history_block}")
            if code:
                parts.append(f"Redacted Code Snippet:\n{redact_sensitive(code[:1500])}")
            parts.append(f"User Question: {clean_q}")
            user_prompt = "\n\n".join(parts)

            answer = self.llm.chat(sys_prompt, user_prompt)
            if answer:
                answer = redact_sensitive(answer)
                llm_used = True

        if not answer:
            if not retrieved:
                answer = (
                    "I am the CODE QUAL v4.0 Assistant. Ask me about how CODE QUAL works, scoring & PR gates, "
                    "Dashboard/History/Settings features, or paste/analyze code to ask about specific findings."
                )
            else:
                bullets = "\n".join(f"- **{r['source']}**: {r['text'][:300]}" for r in retrieved[:4])
                answer = (
                    f"Based on CODE QUAL documentation and your current context ({ctx_str}):\n\n{bullets}"
                )

        self.sessions[sid].append({"role": "user", "content": clean_q})
        self.sessions[sid].append({"role": "assistant", "content": answer[:600]})
        self.sessions[sid] = self.sessions[sid][-(MAX_HISTORY_TURNS * 2) :]

        return {
            "answer": answer,
            "session_id": sid,
            "turn_count": len(self.sessions[sid]) // 2,
            "citations": [{"source": r["source"], "score": r["score"]} for r in retrieved],
            "retrieval_count": len(retrieved),
            "llm_used": llm_used,
            "index_size": self.index.ntotal,
        }
