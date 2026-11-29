# ⚡ CODE QUAL v3.0 — Multi-Agent Code Review & Security Analyzer

A parallel, fault-isolated multi-agent code quality, syntax, and security analyzer for **Python** and **Java**, served with an interactive web UI on port **4000**.

---

## 🚀 Quick Start

```bash
# 1 — Install dependencies
pip install fastapi uvicorn pytest

# 2 — Run the server
cd analyzer
python main.py
```

Open **http://localhost:4000** in your browser.

---

## 🤖 Multi-Agent Architecture

All 3 specialist agents execute **in parallel** via `ThreadPoolExecutor` under `CoordinatorAgent` with independent fault isolation, cross-agent deduplication, and severity-weighted scoring:

| Agent | Weight | Key Capabilities |
|-------|--------|------------------|
| 🔍 **Syntax Agent** | 35% | Multi-error Python AST & delimiter/quote/colon/indentation scanner; Java braces, semicolons, quotes; line-level fix suggestions |
| 📐 **Quality Agent** | 35% | Unused variables & imports, duplicate functions & repeated blocks, naming conventions, missing exception handling, unreachable code, unnecessary loops/conditions, improper file handling (`open` without `with`, unclosed Java streams), cyclomatic complexity, division-by-zero risks, AST-failure fallback (never 100/100 on fallback) |
| 🔒 **Security Agent** | 30% | Hardcoded secrets (with placeholder false-positive reduction), SQL injection (f-strings, `.format()`, `+`), `eval()`/`exec()`, command injection, insecure password storage & weak crypto (MD5/SHA1/DES/ECB), path traversal, unsafe deserialization (`pickle`/`yaml.load`/`ObjectInputStream`), secure replacement snippets |

### Scoring & Safety Rules
- Scores are normalized to **0–100** with distinct penalties for Critical, Warning, and Info findings.
- If **critical security vulnerabilities** are detected, the final score is **capped at 59.0** so critical risks are never masked.
- If an agent fails, the report marks `analysis_status: "incomplete"` while preserving other agents' results.
- Uploaded code is **never executed** (pure AST + static analysis).

---

## 🔧 Code Correction & UI Features

- **Auto-Fix & Side-by-Side Diff** — Safe automated fixes (`== None` -> `is None`, missing colons/semicolons, `eval` -> `ast.literal_eval`, `md5/sha1` -> `sha256`, `yaml.load` -> `yaml.safe_load`, etc.) with highlighted changed lines, copy/export, and **Before/After Score Comparison** on reanalysis.
- **Interactive Editor** — Line-number gutter with severity dots, inline line error highlights, and **click-to-jump** from any finding.
- **Auto Language Detection** — Supports `auto`, `python`, and `java`.
- **Print / PDF Report** — Clean light-mode `@media print` stylesheet.

---

## 🧪 Running Tests

```bash
cd analyzer
pytest test_analyzer.py -v
```

Includes 18 tests covering valid/invalid Python & Java, independent agents, fault isolation, security cap, AutoFixer, 2100-line files, empty/unsupported inputs, non-execution safety, and accuracy/false-positive rate benchmarks.
