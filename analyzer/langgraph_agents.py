"""
CODE QUAL v4.0 — Hybrid AI Multi-Agent Architecture powered by LangGraph
Implements:
  1. Orchestrator Agent        (profiling, dynamic tool routing, parallel dispatch)
  2. Security Analysis Agent   (role, goal, tool selection, static + LLM reasoning)
  3. Code Quality Agent        (role, goal, tool selection, AST + fallback + LLM reasoning)
  4. Performance Analysis Agent(role, goal, tool selection, complexity/IO/alloc + LLM reasoning)
  5. Validation & Scoring Node (cross-agent deduplication, confidence & severity scoring)
  6. Remediation Agent         (corrected code generation & best-practice recommendations)
  7. PR Summary Agent          (executive PR review summary, risk level, merge decision)
"""

import ast
import logging
import operator
import os
import re
import time
import uuid
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import (
    AutoFixer,
    QualityAgent as StaticQualityAgent,
    SecurityAgent as StaticSecurityAgent,
    SyntaxAgent as StaticSyntaxAgent,
    _compute_agent_score,
    _dedupe_issues,
    check_external_tools,
    detect_language,
    grade_label,
    make_issue,
    run_optional_python_tools,
)
from llm_client import OllamaClient

logger = logging.getLogger("codequal.langgraph")


# ─── Shared LangGraph State ──────────────────────────────────────────────────

class CodeQualState(TypedDict):
    code: str
    language: str
    filename: Optional[str]
    detected_language: str
    language_confidence: float
    language_reason: str
    code_lines: int
    code_profile: Dict[str, Any]
    orchestrator_plan: Dict[str, Any]
    llm_available: bool

    # Parallel fan-in reducers
    raw_findings: Annotated[List[Dict[str, Any]], operator.add]
    agent_reports: Annotated[List[Dict[str, Any]], operator.add]
    agent_traces: Annotated[List[Dict[str, Any]], operator.add]

    # Post-validation & synthesis
    validated_issues: List[Dict[str, Any]]
    final_score: float
    grade: str
    analysis_status: str
    failed_agents: List[str]
    score_capped_reason: Optional[str]
    remediation: Dict[str, Any]
    recommendations_report: Dict[str, Any]
    pr_summary: Dict[str, Any]


# ─── Helper: Enrich findings with confidence & explanation ───────────────────

def _enrich_issue(
    iss: Dict[str, Any],
    agent_name: str,
    confidence: float,
    explanation: str = "",
    tool_used: str = "static_ast",
) -> Dict[str, Any]:
    enriched = dict(iss)
    enriched["agent"] = agent_name
    enriched["confidence"] = round(max(0.1, min(1.0, confidence)), 2)
    enriched["explanation"] = explanation or enriched.get("suggestion") or enriched.get("message", "")
    enriched["tool_used"] = tool_used
    return enriched


# ═════════════════════════════════════════════════════════════════════════════
# 1. ORCHESTRATOR AGENT
# ═════════════════════════════════════════════════════════════════════════════

class OrchestratorAgent:
    role = "Lead Inspection Orchestrator"
    goal = "Profile submitted source code, select optimal tools, and dispatch specialist agents in parallel."
    tools = ["language_detector", "code_profiler", "syntax_precheck", "external_tool_probe"]

    def __init__(self, llm: OllamaClient):
        self.llm = llm
        self.syntax_checker = StaticSyntaxAgent()

    def run(self, state: CodeQualState) -> Dict[str, Any]:
        t0 = time.time()
        code = state["code"]
        filename = state.get("filename")
        req_lang = state.get("language", "auto").lower()

        detected_lang, conf, reason = detect_language(code, filename)
        target_lang = detected_lang if req_lang == "auto" else req_lang

        # Profile code characteristics so specialist agents can select appropriate tools
        lines = code.split("\n")
        profile = {
            "line_count": len(lines),
            "char_count": len(code),
            "has_sql_tokens": bool(re.search(r'(?i)\b(SELECT|INSERT|UPDATE|DELETE|execute|Statement|createStatement)\b', code)),
            "has_io_or_network": bool(re.search(r'\b(open|requests|urllib|FileInputStream|BufferedReader|Scanner|Files\.)\b', code)),
            "has_loops": bool(re.search(r'\b(for|while)\b', code)),
            "has_crypto_or_secrets": bool(re.search(r'(?i)(password|secret|api_key|apiKey|token|md5|sha1|Cipher|MessageDigest|pickle|yaml|eval|exec)', code)),
            "has_functions_or_classes": bool(re.search(r'\b(def |class |public |private |void )\b', code)),
        }

        llm_health = self.llm.check_health()
        enable_llm_agents = os.getenv("ENABLE_LLM_AGENTS", "false").lower() in ("1", "true", "yes")

        # Run syntax pre-check so AST-failure fallback decisions are informed
        syntax_res = self.syntax_checker.analyze(code, target_lang)
        syntax_findings = [
            _enrich_issue(
                iss,
                "Syntax & Structure",
                confidence=0.95 if iss["severity"] == "critical" else 0.85,
                explanation=f"Syntax check flagged line {iss['line']}: {iss['message']} {iss.get('suggestion', '')}".strip(),
                tool_used="syntax_scanner",
            )
            for iss in syntax_res["issues"]
        ]
        syntax_res["issues"] = syntax_findings
        syntax_res["role"] = "Syntax & Structural Parser"
        syntax_res["tools_selected"] = ["ast_parser" if target_lang == "python" else "java_structural_parser", "delimiter_scanner"]

        selected_agents = ["Security Analysis Agent", "Code Quality Agent", "Performance Analysis Agent"]
        plan = {
            "orchestrator": self.role,
            "target_language": target_lang,
            "profile": profile,
            "dispatched_agents": selected_agents,
            "execution_mode": "parallel_langgraph",
            "llm_mode": "ollama" if (llm_health["available"] and enable_llm_agents) else "hybrid_fallback",
        }

        trace = {
            "agent": "Orchestrator Agent",
            "role": self.role,
            "goal": self.goal,
            "tools_selected": self.tools,
            "decision": f"Dispatched {len(selected_agents)} parallel agents for {target_lang} ({len(lines)} lines).",
            "elapsed_ms": int((time.time() - t0) * 1000),
            "status": "completed",
        }

        return {
            "language": target_lang,
            "detected_language": detected_lang,
            "language_confidence": round(conf, 2),
            "language_reason": reason,
            "code_lines": len(lines),
            "code_profile": profile,
            "orchestrator_plan": plan,
            "llm_available": bool(llm_health["available"] and enable_llm_agents),
            "raw_findings": syntax_findings,
            "agent_reports": [syntax_res],
            "agent_traces": [trace],
        }


# ═════════════════════════════════════════════════════════════════════════════
# 2. SECURITY ANALYSIS AGENT
# ═════════════════════════════════════════════════════════════════════════════

class SecurityAnalysisAgent:
    name = "Security Analysis Agent"
    icon = "🔒"
    role = "Application Security Auditor"
    goal = "Identify exploitable vulnerabilities, eliminate false positives, and provide secure replacements."
    available_tools = [
        "ast_sqli_scanner",
        "secret_pattern_scanner",
        "command_deser_scanner",
        "bandit_cli",
        "ollama_security_reasoner",
    ]

    def __init__(self, llm: OllamaClient):
        self.llm = llm
        self.static_sec = StaticSecurityAgent()

    def run(self, state: CodeQualState) -> Dict[str, Any]:
        t0 = time.time()
        try:
            code = state["code"]
            lang = state["language"]
            profile = state.get("code_profile", {})

            # Dynamic tool selection based on code profile
            selected_tools = ["secret_pattern_scanner"]
            if profile.get("has_sql_tokens"):
                selected_tools.append("ast_sqli_scanner")
            if profile.get("has_crypto_or_secrets") or profile.get("has_io_or_network"):
                selected_tools.append("command_deser_scanner")
            if lang == "python" and check_external_tools().get("bandit"):
                selected_tools.append("bandit_cli")

            static_res = self.static_sec.analyze(code, lang)
            findings = []
            for iss in static_res["issues"]:
                conf = 0.94 if iss["severity"] == "critical" else (0.84 if iss["severity"] == "warning" else 0.72)
                expl = (
                    f"[{iss.get('category', 'security').upper()}] {iss['message']} "
                    f"Impact: Could allow unauthorized access, data exposure, or code execution. "
                    f"Fix: {iss.get('suggestion', '')}"
                ).strip()
                findings.append(_enrich_issue(iss, self.name, confidence=conf, explanation=expl, tool_used="+".join(selected_tools[:2])))

            # Optional Bandit CLI enrichment when installed
            if "bandit_cli" in selected_tools:
                for b_iss in run_optional_python_tools(code):
                    if b_iss.get("category") == "bandit":
                        findings.append(_enrich_issue(b_iss, self.name, confidence=0.88, explanation=b_iss["message"], tool_used="bandit_cli"))

            # LLM-based contextual reasoning (Ollama when available, hybrid contextual check otherwise)
            llm_notes = ""
            if state.get("llm_available"):
                selected_tools.append("ollama_security_reasoner")
                llm_out = self.llm.chat_json(
                    "You are an Application Security Auditor. Analyze the code for subtle security vulnerabilities "
                    "(auth bypass, SSRF, injection, insecure defaults). Return JSON: "
                    '{"extra_findings":[{"severity":"critical|warning|info","line":1,"message":"...","explanation":"...","replacement":"...","confidence":0.85}],"contextual_note":"..."}',
                    f"Language: {lang}\nCode:\n```{lang}\n{code[:3500]}\n```",
                )
                if llm_out:
                    llm_notes = llm_out.get("contextual_note", "")
                    for ef in llm_out.get("extra_findings", [])[:3]:
                        iss = make_issue(
                            ef.get("severity", "warning"),
                            int(ef.get("line", 1)),
                            ef.get("message", "Contextual security risk"),
                            ef.get("explanation", ""),
                            category="ai_security",
                            replacement=ef.get("replacement", ""),
                        )
                        findings.append(_enrich_issue(
                            iss, self.name,
                            confidence=float(ef.get("confidence", 0.78)),
                            explanation=ef.get("explanation", iss["message"]),
                            tool_used="ollama_security_reasoner",
                        ))

            findings = _dedupe_issues(findings)
            score = _compute_agent_score(findings, crit_pen=25, warn_pen=12, info_pen=3)

            report = {
                "agent": self.name,
                "icon": self.icon,
                "role": self.role,
                "goal": self.goal,
                "tools_selected": selected_tools,
                "status": "completed",
                "elapsed_ms": int((time.time() - t0) * 1000),
                "score": score,
                "issues": findings,
                "summary": f"{len(findings)} security issue(s) detected. {llm_notes}".strip(),
            }
            trace = {
                "agent": self.name,
                "role": self.role,
                "goal": self.goal,
                "tools_selected": selected_tools,
                "decision": f"Selected {len(selected_tools)} security tools; found {len(findings)} issue(s).",
                "elapsed_ms": report["elapsed_ms"],
                "status": "completed",
            }
            return {"raw_findings": findings, "agent_reports": [report], "agent_traces": [trace]}
        except Exception as exc:
            logger.exception("SecurityAnalysisAgent failed")
            return _failed_agent_output(self.name, self.icon, self.role, exc, t0)


# ═════════════════════════════════════════════════════════════════════════════
# 3. CODE QUALITY AGENT
# ═════════════════════════════════════════════════════════════════════════════

class CodeQualityAgent:
    name = "Code Quality Agent"
    icon = "📐"
    role = "Maintainability & Clean Code Architect"
    goal = "Evaluate modularity, dead code, error handling, naming conventions, and runtime safety."
    available_tools = [
        "ast_quality_analyzer",
        "duplicate_detector",
        "fallback_regex_scanner",
        "ruff_cli",
        "ollama_quality_reasoner",
    ]

    def __init__(self, llm: OllamaClient):
        self.llm = llm
        self.static_qual = StaticQualityAgent()

    def run(self, state: CodeQualState) -> Dict[str, Any]:
        t0 = time.time()
        try:
            code = state["code"]
            lang = state["language"]

            selected_tools = ["ast_quality_analyzer" if lang == "python" else "java_structural_analyzer", "duplicate_detector"]
            if lang == "python" and check_external_tools().get("ruff"):
                selected_tools.append("ruff_cli")

            static_res = self.static_qual.analyze(code, lang)
            if static_res.get("mode") == "fallback":
                selected_tools = ["fallback_regex_scanner", "duplicate_detector"]

            findings = []
            for iss in static_res["issues"]:
                conf = 0.92 if iss["severity"] == "critical" else (0.85 if iss["severity"] == "warning" else 0.75)
                expl = (
                    f"[{iss.get('category', 'quality').upper()}] {iss['message']} "
                    f"Recommendation: {iss.get('suggestion', 'Refactor for clarity and safety.')}"
                ).strip()
                findings.append(_enrich_issue(iss, self.name, confidence=conf, explanation=expl, tool_used=selected_tools[0]))

            if "ruff_cli" in selected_tools:
                for r_iss in run_optional_python_tools(code):
                    if r_iss.get("category") == "ruff":
                        findings.append(_enrich_issue(r_iss, self.name, confidence=0.90, explanation=r_iss["message"], tool_used="ruff_cli"))

            if state.get("llm_available"):
                selected_tools.append("ollama_quality_reasoner")
                llm_out = self.llm.chat_json(
                    "You are a Senior Clean Code Architect. Identify maintainability, design, or error-handling gaps. "
                    'Return JSON: {"extra_findings":[{"severity":"warning|info","line":1,"message":"...","explanation":"...","confidence":0.8}]}',
                    f"Language: {lang}\nCode:\n```{lang}\n{code[:3500]}\n```",
                )
                if llm_out:
                    for ef in llm_out.get("extra_findings", [])[:2]:
                        iss = make_issue(
                            ef.get("severity", "info"),
                            int(ef.get("line", 1)),
                            ef.get("message", "Code quality improvement"),
                            ef.get("explanation", ""),
                            category="ai_quality",
                        )
                        findings.append(_enrich_issue(
                            iss, self.name,
                            confidence=float(ef.get("confidence", 0.76)),
                            explanation=ef.get("explanation", iss["message"]),
                            tool_used="ollama_quality_reasoner",
                        ))

            findings = _dedupe_issues(findings)
            score = _compute_agent_score(findings, crit_pen=18, warn_pen=7, info_pen=2)
            if static_res.get("mode") == "fallback":
                score = min(score, 85.0)

            report = {
                "agent": self.name,
                "icon": self.icon,
                "role": self.role,
                "goal": self.goal,
                "tools_selected": selected_tools,
                "status": static_res["status"],
                "mode": static_res.get("mode", "ast"),
                "elapsed_ms": int((time.time() - t0) * 1000),
                "score": score,
                "issues": findings,
                "summary": f"{len(findings)} quality issue(s) detected ({static_res.get('mode', 'ast')} mode).",
            }
            trace = {
                "agent": self.name,
                "role": self.role,
                "goal": self.goal,
                "tools_selected": selected_tools,
                "decision": f"Ran in {static_res.get('mode', 'ast')} mode using {', '.join(selected_tools)}.",
                "elapsed_ms": report["elapsed_ms"],
                "status": report["status"],
            }
            return {"raw_findings": findings, "agent_reports": [report], "agent_traces": [trace]}
        except Exception as exc:
            logger.exception("CodeQualityAgent failed")
            return _failed_agent_output(self.name, self.icon, self.role, exc, t0)


# ═════════════════════════════════════════════════════════════════════════════
# 4. PERFORMANCE ANALYSIS AGENT
# ═════════════════════════════════════════════════════════════════════════════

class PerformanceAnalysisAgent:
    name = "Performance Analysis Agent"
    icon = "⚡"
    role = "Runtime Performance & Complexity Profiler"
    goal = "Detect algorithmic bottlenecks, O(n^2) loops, memory spikes, and inefficient I/O patterns."
    available_tools = [
        "nested_loop_profiler",
        "string_concat_profiler",
        "io_in_loop_scanner",
        "memory_allocation_scanner",
        "ollama_performance_reasoner",
    ]

    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def run(self, state: CodeQualState) -> Dict[str, Any]:
        t0 = time.time()
        try:
            code = state["code"]
            lang = state["language"]
            profile = state.get("code_profile", {})
            lines = code.split("\n")

            selected_tools = ["memory_allocation_scanner"]
            if profile.get("has_loops"):
                selected_tools.extend(["nested_loop_profiler", "string_concat_profiler"])
            if profile.get("has_io_or_network") or profile.get("has_sql_tokens"):
                selected_tools.append("io_in_loop_scanner")

            findings: List[Dict[str, Any]] = []

            if lang == "python":
                self._analyze_python_perf(code, lines, findings)
            else:
                self._analyze_java_perf(lines, findings)

            if state.get("llm_available"):
                selected_tools.append("ollama_performance_reasoner")
                llm_out = self.llm.chat_json(
                    "You are a Runtime Performance Engineer. Identify algorithmic complexity or I/O bottlenecks. "
                    'Return JSON: {"extra_findings":[{"severity":"warning|info","line":1,"message":"...","explanation":"...","confidence":0.8}]}',
                    f"Language: {lang}\nCode:\n```{lang}\n{code[:3500]}\n```",
                )
                if llm_out:
                    for ef in llm_out.get("extra_findings", [])[:2]:
                        iss = make_issue(
                            ef.get("severity", "warning"),
                            int(ef.get("line", 1)),
                            ef.get("message", "Performance bottleneck"),
                            ef.get("explanation", ""),
                            category="ai_performance",
                        )
                        findings.append(_enrich_issue(
                            iss, self.name,
                            confidence=float(ef.get("confidence", 0.77)),
                            explanation=ef.get("explanation", iss["message"]),
                            tool_used="ollama_performance_reasoner",
                        ))

            findings = _dedupe_issues(findings)
            score = _compute_agent_score(findings, crit_pen=20, warn_pen=9, info_pen=3)

            report = {
                "agent": self.name,
                "icon": self.icon,
                "role": self.role,
                "goal": self.goal,
                "tools_selected": selected_tools,
                "status": "completed",
                "elapsed_ms": int((time.time() - t0) * 1000),
                "score": score,
                "issues": findings,
                "summary": f"{len(findings)} performance issue(s) detected.",
            }
            trace = {
                "agent": self.name,
                "role": self.role,
                "goal": self.goal,
                "tools_selected": selected_tools,
                "decision": f"Profiled complexity & I/O with {', '.join(selected_tools)}.",
                "elapsed_ms": report["elapsed_ms"],
                "status": "completed",
            }
            return {"raw_findings": findings, "agent_reports": [report], "agent_traces": [trace]}
        except Exception as exc:
            logger.exception("PerformanceAnalysisAgent failed")
            return _failed_agent_output(self.name, self.icon, self.role, exc, t0)

    def _analyze_python_perf(self, code: str, lines: List[str], findings: List[Dict[str, Any]]) -> None:
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                    # Check loop depth >= 2 (O(n^2)+) and I/O / DB inside loop
                    for child in ast.walk(node):
                        if child is not node and isinstance(child, (ast.For, ast.AsyncFor, ast.While)):
                            findings.append(_enrich_issue(
                                make_issue(
                                    "warning", node.lineno,
                                    "Nested loop creates O(n^2) or worse time complexity.",
                                    "Pre-index data in a `dict` or `set` to achieve O(n) lookup.",
                                    category="algorithmic_complexity",
                                ),
                                self.name, 0.90,
                                "Nested iteration scales quadratically with input size; hash-based lookups reduce this to linear time.",
                                "nested_loop_profiler",
                            ))
                            break

                    for child in ast.walk(node):
                        # String += inside loop
                        if isinstance(child, ast.AugAssign) and isinstance(child.op, ast.Add):
                            if isinstance(child.target, ast.Name) and any(k in child.target.id.lower() for k in ("str", "res", "out", "sql", "msg", "html", "text", "buf")):
                                findings.append(_enrich_issue(
                                    make_issue(
                                        "warning", child.lineno,
                                        f"Repeated string concatenation (`{child.target.id} += ...`) inside loop.",
                                        "Accumulate fragments in a list and join once with `''.join(parts)`.",
                                        category="string_concat",
                                        replacement="# parts.append(chunk) -> ''.join(parts)",
                                    ),
                                    self.name, 0.86,
                                    "Immutable string concatenation in loops reallocates memory on each iteration (O(n^2)).",
                                    "string_concat_profiler",
                                ))
                        # N+1 / I/O inside loop
                        if isinstance(child, ast.Call):
                            fn = child.func
                            fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                            if fname in ("execute", "executemany", "get", "post", "urlopen", "connect", "sleep"):
                                findings.append(_enrich_issue(
                                    make_issue(
                                        "warning", child.lineno,
                                        f"Potential N+1 / blocking I/O call `{fname}()` inside loop.",
                                        "Batch queries or reuse sessions outside the loop.",
                                        category="io_in_loop",
                                    ),
                                    self.name, 0.85,
                                    f"Calling `{fname}()` per iteration multiplies network/DB round-trip latency.",
                                    "io_in_loop_scanner",
                                ))
                                break

                # Large memory readlines()
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "readlines":
                    findings.append(_enrich_issue(
                        make_issue(
                            "info", node.lineno,
                            "`readlines()` loads the entire file into memory at once.",
                            "Iterate directly over the file object (`for line in f:`) for O(1) memory streaming.",
                            category="memory_allocation",
                            replacement="for line in f:",
                        ),
                        self.name, 0.88,
                        "Streaming line-by-line prevents OOM spikes on large files.",
                        "memory_allocation_scanner",
                    ))
        except SyntaxError:
            # Regex fallback for performance checks
            for idx, ln in enumerate(lines, 1):
                if ".readlines()" in ln:
                    findings.append(_enrich_issue(
                        make_issue("info", idx, "`readlines()` loads entire file into memory.", "Iterate `for line in f:`.", category="memory_allocation"),
                        self.name, 0.80, "Streaming avoids loading large files into RAM.", "memory_allocation_scanner",
                    ))

    def _analyze_java_perf(self, lines: List[str], findings: List[Dict[str, Any]]) -> None:
        in_loop = False
        loop_depth = 0
        for idx, raw in enumerate(lines, 1):
            s = raw.strip()
            if re.match(r'^(for|while)\s*\(', s):
                loop_depth += 1
                in_loop = True
                if loop_depth >= 2:
                    findings.append(_enrich_issue(
                        make_issue("warning", idx, "Nested loop detected — potential O(n^2) complexity.", "Use a `HashMap`/`HashSet` to reduce nested iteration.", category="algorithmic_complexity"),
                        self.name, 0.85, "Nested loops degrade rapidly at scale.", "nested_loop_profiler",
                    ))
            if in_loop and re.search(r'\+\s*=\s*["\']|\bString\s+\w+\s*=.*\+', s):
                findings.append(_enrich_issue(
                    make_issue("warning", idx, "String concatenation inside Java loop.", "Use `StringBuilder` instead of `+` inside loops.", category="string_concat", replacement="StringBuilder sb = new StringBuilder();"),
                    self.name, 0.85, "Java creates a new String object on every loop concatenation.", "string_concat_profiler",
                ))
            if re.search(r'\bnew\s+(Vector|Hashtable)\s*[<(]', s):
                findings.append(_enrich_issue(
                    make_issue("info", idx, "Legacy synchronized collection (`Vector`/`Hashtable`) adds lock overhead.", "Use `ArrayList` or `HashMap` / `ConcurrentHashMap`.", category="legacy_collection"),
                    self.name, 0.90, "Uncontended synchronization slows single-threaded paths.", "memory_allocation_scanner",
                ))
            if "}" in s and loop_depth > 0:
                loop_depth = max(0, loop_depth - s.count("}"))
                if loop_depth == 0:
                    in_loop = False


# ═════════════════════════════════════════════════════════════════════════════
# 5. VALIDATION, DEDUPLICATION & SCORING NODE
# ═════════════════════════════════════════════════════════════════════════════

def validation_node(state: CodeQualState) -> Dict[str, Any]:
    t0 = time.time()
    code_lines = max(1, state.get("code_lines", 1))
    reports = state.get("agent_reports", [])
    raw = state.get("raw_findings", [])

    # Validate line numbers and deduplicate across all agents
    seen = set()
    validated: List[Dict[str, Any]] = []
    for item in raw:
        ln = item.get("line", 0)
        if ln > code_lines:
            item = dict(item)
            item["line"] = code_lines
        norm_msg = re.sub(r'[^a-z0-9]', '', item.get("message", "")[:42].lower())
        key = (item["line"], norm_msg)
        if key not in seen:
            seen.add(key)
            validated.append(item)

    sev_order = {"critical": 0, "warning": 1, "info": 2}
    validated.sort(key=lambda x: (sev_order.get(x["severity"], 9), x["line"], -x.get("confidence", 0.5)))

    failed_agents = [r["agent"] for r in reports if r.get("status") == "failed"]
    partial_agents = [r["agent"] for r in reports if r.get("status") == "fallback"]

    weights = {
        "Syntax & Structure": 0.25,
        "Security Analysis Agent": 0.30,
        "Code Quality Agent": 0.25,
        "Performance Analysis Agent": 0.20,
    }
    total_w = sum(weights.get(r["agent"], 0.25) for r in reports if r.get("status") != "failed")
    if total_w > 0:
        weighted = sum(
            r["score"] * weights.get(r["agent"], 0.25)
            for r in reports
            if r.get("status") != "failed"
        ) / total_w
    else:
        weighted = 0.0

    final_score = round(max(0.0, min(100.0, weighted)), 1)

    # Critical security vulnerability cap
    sec_criticals = sum(
        1 for i in validated
        if i.get("agent") == "Security Analysis Agent" and i.get("severity") == "critical"
    )
    cap_reason = None
    if sec_criticals > 0 and final_score > 59.0:
        final_score = 59.0
        cap_reason = f"Score capped at 59.0 due to {sec_criticals} critical security vulnerability(ies)."

    status = "incomplete" if failed_agents else ("partial" if partial_agents else "complete")

    trace = {
        "agent": "Validation & Scoring Node",
        "role": "Cross-Agent Validator",
        "goal": "Eliminate duplicates, validate line numbers, and compute severity/confidence-weighted score.",
        "tools_selected": ["deduplicator", "severity_scorer", "security_cap_guard"],
        "decision": f"Validated {len(validated)} unique finding(s) from {len(raw)} raw finding(s). Final score: {final_score}.",
        "elapsed_ms": int((time.time() - t0) * 1000),
        "status": "completed",
    }

    return {
        "validated_issues": validated,
        "final_score": final_score,
        "grade": grade_label(final_score),
        "analysis_status": status,
        "failed_agents": failed_agents,
        "score_capped_reason": cap_reason,
        "agent_traces": [trace],
    }


# ═════════════════════════════════════════════════════════════════════════════
# 6. REMEDIATION AGENT
# ═════════════════════════════════════════════════════════════════════════════

class RemediationAgent:
    name = "Remediation Agent"
    role = "Automated Code Remediation Engineer"
    goal = "Generate safe corrected code and prioritized best-practice recommendations."
    tools = ["safe_autofixer", "best_practice_recommender", "ollama_remediation_synthesizer"]

    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def run(self, state: CodeQualState) -> Dict[str, Any]:
        t0 = time.time()
        code = state["code"]
        lang = state["language"]
        issues = state.get("validated_issues", [])

        fix_res = AutoFixer.fix(code, lang)

        # Build prioritized best-practice recommendations
        recs: List[str] = []
        seen_cats = set()
        for iss in issues:
            cat = iss.get("category", "general")
            sug = iss.get("suggestion", "").strip()
            if sug and cat not in seen_cats:
                seen_cats.add(cat)
                recs.append(f"[{iss['severity'].upper()}] {sug}")
            if len(recs) >= 6:
                break

        if not recs:
            recs.append("Code adheres to syntax, quality, security, and performance best practices.")

        remediation = {
            "corrected_code": fix_res["corrected_code"],
            "original_code": fix_res["original_code"],
            "fixes_applied": fix_res["fixes_applied"],
            "changed_lines": fix_res["changed_lines"],
            "changes": fix_res["changes"],
            "recommendations": recs,
        }

        trace = {
            "agent": self.name,
            "role": self.role,
            "goal": self.goal,
            "tools_selected": self.tools[:2],
            "decision": f"Generated {fix_res['fixes_applied']} safe code correction(s) and {len(recs)} recommendation(s).",
            "elapsed_ms": int((time.time() - t0) * 1000),
            "status": "completed",
        }
        return {"remediation": remediation, "agent_traces": [trace]}


# ═════════════════════════════════════════════════════════════════════════════
# 6B. RECOMMENDATION AGENT
# ═════════════════════════════════════════════════════════════════════════════

class RecommendationAgent:
    name = "Recommendation Agent"
    icon = "💡"
    role = "Best Practices & Architecture Advisor"
    goal = "Synthesize prioritized engineering recommendations, refactoring tips, and hardening steps."
    tools = ["pattern_advisor", "security_hardening_guide", "ollama_advisor"]

    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def run(self, state: CodeQualState) -> Dict[str, Any]:
        t0 = time.time()
        issues = state.get("validated_issues", [])
        lang = state.get("language", "python")
        selected_tools = ["pattern_advisor", "security_hardening_guide"]

        items: List[Dict[str, Any]] = []
        seen_cats = set()
        for iss in issues:
            cat = iss.get("category", "general")
            if cat in seen_cats:
                continue
            seen_cats.add(cat)
            items.append({
                "priority": "HIGH" if iss["severity"] == "critical" else ("MEDIUM" if iss["severity"] == "warning" else "LOW"),
                "category": cat,
                "title": iss.get("message", ""),
                "action": iss.get("suggestion", "Refactor following language best practices."),
                "code_example": iss.get("replacement", ""),
                "source_agent": iss.get("agent", ""),
                "line": iss.get("line", 0),
            })
            if len(items) >= 8:
                break

        if not items:
            items.append({
                "priority": "LOW",
                "category": "best_practice",
                "title": f"Clean {lang.upper()} implementation",
                "action": "Maintain automated linting, unit tests, and type annotations as the codebase grows.",
                "code_example": "",
                "source_agent": self.name,
                "line": 0,
            })

        if state.get("llm_available") and issues:
            selected_tools.append("ollama_advisor")
            ai_tip = self.llm.chat(
                "You are a Staff Software Engineer. Give 1 concise architectural recommendation in 1-2 sentences.",
                f"Language: {lang}. Top issues: {issues[:4]}",
            )
            if ai_tip:
                items.insert(0, {
                    "priority": "HIGH",
                    "category": "ai_architecture_advice",
                    "title": "AI Architectural Guidance",
                    "action": ai_tip,
                    "code_example": "",
                    "source_agent": self.name,
                    "line": 0,
                })

        report = {
            "agent": self.name,
            "icon": self.icon,
            "role": self.role,
            "goal": self.goal,
            "tools_selected": selected_tools,
            "status": "completed",
            "elapsed_ms": int((time.time() - t0) * 1000),
            "items": items,
            "summary": f"Generated {len(items)} prioritized recommendation(s).",
        }
        trace = {
            "agent": self.name,
            "role": self.role,
            "goal": self.goal,
            "tools_selected": selected_tools,
            "decision": f"Produced {len(items)} prioritized recommendation(s).",
            "elapsed_ms": report["elapsed_ms"],
            "status": "completed",
        }
        return {"recommendations_report": report, "agent_traces": [trace]}


# ═════════════════════════════════════════════════════════════════════════════
# 7. PR SUMMARY AGENT
# ═════════════════════════════════════════════════════════════════════════════

class PRSummaryAgent:
    name = "PR Summary Agent"
    role = "Pull Request Review & Release Gatekeeper"
    goal = "Synthesize inspection outcomes into an actionable PR review summary and merge recommendation."
    tools = ["risk_assessor", "checklist_builder", "ollama_pr_writer"]

    def __init__(self, llm: OllamaClient):
        self.llm = llm

    def run(self, state: CodeQualState) -> Dict[str, Any]:
        t0 = time.time()
        issues = state.get("validated_issues", [])
        score = state.get("final_score", 0.0)
        lang = state.get("language", "python")

        crit = sum(1 for i in issues if i["severity"] == "critical")
        warn = sum(1 for i in issues if i["severity"] == "warning")
        info = sum(1 for i in issues if i["severity"] == "info")

        if crit > 0 or score < 60:
            decision = "REQUEST_CHANGES"
            risk_level = "HIGH"
        elif warn > 2 or score < 80:
            decision = "COMMENT"
            risk_level = "MEDIUM"
        else:
            decision = "APPROVE"
            risk_level = "LOW"

        top_blockers = [
            f"L{i['line']}: {i['message']} ({i['agent']})"
            for i in issues if i["severity"] == "critical"
        ][:5]

        exec_summary = (
            f"Inspected {state.get('code_lines', 0)} lines of {lang.upper()} code across "
            f"Syntax, Security, Quality, and Performance agents. "
            f"Final Score: {score}/100 ({state.get('grade')}). "
            f"Found {crit} critical, {warn} warning, and {info} informational issue(s)."
        )

        if state.get("llm_available") and issues:
            ai_sum = self.llm.chat(
                "You are a concise Principal Engineer writing a 2-sentence PR review summary.",
                f"Score: {score}/100, Decision: {decision}, Top findings: {issues[:5]}",
            )
            if ai_sum:
                exec_summary = ai_sum

        pr_summary = {
            "decision": decision,
            "risk_level": risk_level,
            "executive_summary": exec_summary,
            "top_blockers": top_blockers,
            "checklist": [
                {"item": "Zero critical security vulnerabilities", "passed": crit == 0},
                {"item": "No syntax or AST parse blockers", "passed": state.get("analysis_status") == "complete"},
                {"item": "Overall quality score >= 75", "passed": score >= 75},
            ],
        }

        trace = {
            "agent": self.name,
            "role": self.role,
            "goal": self.goal,
            "tools_selected": self.tools[:2],
            "decision": f"PR Decision: {decision} (Risk: {risk_level}).",
            "elapsed_ms": int((time.time() - t0) * 1000),
            "status": "completed",
        }
        return {"pr_summary": pr_summary, "agent_traces": [trace]}


def _failed_agent_output(name: str, icon: str, role: str, exc: Exception, t0: float) -> Dict[str, Any]:
    elapsed = int((time.time() - t0) * 1000)
    err_issue = _enrich_issue(
        make_issue("critical", 0, f"{name} failed: {exc}", "Inspect logs and retry.", category="agent_error"),
        name, confidence=1.0, explanation=str(exc), tool_used="fault_guard",
    )
    return {
        "raw_findings": [err_issue],
        "agent_reports": [{
            "agent": name,
            "icon": icon,
            "role": role,
            "status": "failed",
            "elapsed_ms": elapsed,
            "score": 0.0,
            "issues": [err_issue],
            "summary": f"Agent failed: {exc}",
        }],
        "agent_traces": [{
            "agent": name,
            "role": role,
            "status": "failed",
            "elapsed_ms": elapsed,
            "decision": f"Failed gracefully: {exc}",
        }],
    }


# ═════════════════════════════════════════════════════════════════════════════
# LANGGRAPH WORKFLOW COMPILER & COORDINATOR
# ═════════════════════════════════════════════════════════════════════════════

class LangGraphCoordinator:
    """Compiles and executes the LangGraph multi-agent inspection StateGraph."""

    def __init__(self, llm: Optional[OllamaClient] = None):
        self.llm = llm or OllamaClient()
        self.orchestrator = OrchestratorAgent(self.llm)
        self.security_agent = SecurityAnalysisAgent(self.llm)
        self.quality_agent = CodeQualityAgent(self.llm)
        self.performance_agent = PerformanceAnalysisAgent(self.llm)
        self.remediation_agent = RemediationAgent(self.llm)
        self.recommendation_agent = RecommendationAgent(self.llm)
        self.pr_summary_agent = PRSummaryAgent(self.llm)
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(CodeQualState)

        builder.add_node("orchestrator", self.orchestrator.run)
        builder.add_node("security_agent", self.security_agent.run)
        builder.add_node("quality_agent", self.quality_agent.run)
        builder.add_node("performance_agent", self.performance_agent.run)
        builder.add_node("validation", validation_node)
        builder.add_node("remediation", self.remediation_agent.run)
        builder.add_node("recommendation_agent", self.recommendation_agent.run)
        builder.add_node("pr_summary", self.pr_summary_agent.run)

        # Parallel fan-out from orchestrator to the 3 specialist inspection agents
        builder.add_edge(START, "orchestrator")
        builder.add_edge("orchestrator", "security_agent")
        builder.add_edge("orchestrator", "quality_agent")
        builder.add_edge("orchestrator", "performance_agent")

        # Fan-in to validation -> parallel remediation & recommendation -> pr_summary -> END
        builder.add_edge(["security_agent", "quality_agent", "performance_agent"], "validation")
        builder.add_edge("validation", "remediation")
        builder.add_edge("validation", "recommendation_agent")
        builder.add_edge(["remediation", "recommendation_agent"], "pr_summary")
        builder.add_edge("pr_summary", END)

        return builder.compile()

    def run(self, code: str, language: str = "auto", filename: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.time()
        init_state: CodeQualState = {
            "code": code,
            "language": language,
            "filename": filename,
            "detected_language": "python",
            "language_confidence": 0.0,
            "language_reason": "",
            "code_lines": len(code.split("\n")),
            "code_profile": {},
            "orchestrator_plan": {},
            "llm_available": False,
            "raw_findings": [],
            "agent_reports": [],
            "agent_traces": [],
            "validated_issues": [],
            "final_score": 0.0,
            "grade": "Critical",
            "analysis_status": "complete",
            "failed_agents": [],
            "score_capped_reason": None,
            "remediation": {},
            "recommendations_report": {},
            "pr_summary": {},
        }

        final_state = self.graph.invoke(init_state)

        # Order agent reports consistently
        order = {
            "Syntax & Structure": 0,
            "Security Analysis Agent": 1,
            "Code Quality Agent": 2,
            "Performance Analysis Agent": 3,
        }
        ordered_reports = sorted(
            final_state.get("agent_reports", []),
            key=lambda r: order.get(r["agent"], 99),
        )

        validated = final_state.get("validated_issues", [])
        remediation = final_state.get("remediation", {})
        report_map = {r["agent"]: r for r in ordered_reports}
        sec_score = report_map.get("Security Analysis Agent", {}).get("score", 100.0)
        qual_score = report_map.get("Code Quality Agent", {}).get("score", 100.0)
        perf_score = report_map.get("Performance Analysis Agent", {}).get("score", 100.0)
        sec_issues = len(report_map.get("Security Analysis Agent", {}).get("issues", []))
        qual_issues = len(report_map.get("Code Quality Agent", {}).get("issues", []))
        perf_issues = len(report_map.get("Performance Analysis Agent", {}).get("issues", []))
        crit_cnt = sum(1 for i in validated if i["severity"] == "critical")
        warn_cnt = sum(1 for i in validated if i["severity"] == "warning")
        info_cnt = sum(1 for i in validated if i["severity"] == "info")
        final_sc = final_state["final_score"]
        fixes_cnt = int(remediation.get("fixes_applied", 0))
        projected_score = round(min(100.0, max(final_sc, final_sc + min(35.0, fixes_cnt * 12.0 + crit_cnt * 8.0))), 1)
        if crit_cnt == 0 and fixes_cnt == 0:
            projected_score = final_sc

        report_metrics = {
            "domain_scores": {
                "security": round(float(sec_score), 1),
                "quality": round(float(qual_score), 1),
                "performance": round(float(perf_score), 1),
                "overall": round(float(final_sc), 1),
            },
            "issue_breakdown": {
                "critical": crit_cnt,
                "warning": warn_cnt,
                "info": info_cnt,
                "security": sec_issues,
                "quality": qual_issues,
                "performance": perf_issues,
            },
            "pr_improvement": {
                "current_score": round(float(final_sc), 1),
                "projected_score": projected_score,
                "approve_threshold": 80.0,
                "gap_to_approve": round(max(0.0, 80.0 - final_sc), 1),
                "fixes_available": fixes_cnt,
                "decision": final_state["pr_summary"].get("decision", "COMMENT"),
                "risk_level": final_state["pr_summary"].get("risk_level", "MEDIUM"),
            },
        }

        return {
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().isoformat(),
            "language": final_state["language"],
            "detected_language": final_state["detected_language"],
            "language_confidence": final_state["language_confidence"],
            "language_reason": final_state["language_reason"],
            "code_lines": final_state["code_lines"],
            "elapsed_ms": int((time.time() - t0) * 1000),
            "analysis_status": final_state["analysis_status"],
            "failed_agents": final_state["failed_agents"],
            "score_capped_reason": final_state["score_capped_reason"],
            "final_score": final_state["final_score"],
            "grade": final_state["grade"],
            "orchestrator_plan": final_state["orchestrator_plan"],
            "agents": ordered_reports,
            "all_issues": validated,
            "autofix": remediation,
            "remediation": remediation,
            "recommendation_agent": final_state.get("recommendations_report", {}),
            "pr_summary": final_state["pr_summary"],
            "report_metrics": report_metrics,
            "agent_traces": final_state["agent_traces"],
            "llm_status": self.llm.check_health(),
            "tools": check_external_tools(),
            "stats": {
                "total": len(validated),
                "critical": crit_cnt,
                "warning": warn_cnt,
                "info": info_cnt,
            },
        }
