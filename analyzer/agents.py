"""
CODE QUAL v3.0 — Multi-Agent Analysis Engine
Agents:
  1. SyntaxAgent   (Python AST + token/structural multi-error scanner, Java structural scanner)
  2. QualityAgent  (AST + fallback quality scanner: unused vars/imports, duplicates, naming,
                    exception handling, unreachable code, unnecessary loops/conds, file handling,
                    cyclomatic complexity, division-by-zero / runtime risks)
  3. SecurityAgent (Hardcoded secrets with FP-reduction, SQLi incl. f-strings, eval/exec,
                    command injection, insecure password storage, weak crypto, path traversal,
                    unsafe deserialization, secure replacement code)
  4. AutoFixer     (Safe automated corrections + side-by-side line diff)
  5. Coordinator   (Parallel ThreadPoolExecutor execution, fault isolation, deduplication,
                    severity-weighted scoring with critical-security cap)
"""

import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import tokenize
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


# ─── Helpers ─────────────────────────────────────────────────────────────────

def make_issue(
    severity: str,
    line: int,
    message: str,
    suggestion: str = "",
    category: str = "general",
    replacement: str = "",
) -> Dict[str, Any]:
    return {
        "severity": severity,  # critical | warning | info
        "line": max(0, int(line)),
        "message": message,
        "suggestion": suggestion,
        "category": category,
        "replacement": replacement,
    }


def detect_language(code: str, filename: Optional[str] = None) -> Tuple[str, float, str]:
    """Auto-detect Python vs Java from filename extension and code heuristics."""
    if filename:
        low = filename.lower()
        if low.endswith(".py"):
            return "python", 1.0, "filename (.py)"
        if low.endswith(".java"):
            return "java", 1.0, "filename (.java)"

    java_signals = [
        r'\bpublic\s+class\b',
        r'\bpublic\s+static\s+void\s+main\b',
        r'\bSystem\.out\.print',
        r'\bimport\s+java\.',
        r'\bpackage\s+[a-z_][\w.]*;',
        r'\bprivate\s+(?:static\s+)?(?:final\s+)?\w+\s+\w+\s*[;=]',
    ]
    py_signals = [
        r'^\s*def\s+\w+\s*\(',
        r'^\s*import\s+\w+\s*$',
        r'^\s*from\s+\w+\s+import\b',
        r'if\s+__name__\s*==\s*["\']__main__["\']\s*:',
        r'^\s*elif\b',
        r'^\s*except\b.*:',
    ]

    j_score = sum(1 for p in java_signals if re.search(p, code, re.MULTILINE))
    p_score = sum(1 for p in py_signals if re.search(p, code, re.MULTILINE))

    if j_score > p_score:
        return "java", min(0.95, 0.5 + 0.15 * j_score), "syntax heuristics"
    if p_score > j_score:
        return "python", min(0.95, 0.5 + 0.15 * p_score), "syntax heuristics"
    # Fallback tie-breakers
    if ";" in code and "{" in code and "}" in code:
        return "java", 0.6, "braces/semicolons"
    return "python", 0.6, "default"


def _is_comment_or_blank(line: str, language: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if language == "python":
        return s.startswith("#")
    return s.startswith("//") or s.startswith("/*") or s.startswith("*")


def _is_placeholder_secret(val: str) -> bool:
    """Reduce false positives on dummy/placeholder/masked secret values."""
    low = val.strip().lower()
    placeholders = (
        "your_", "example", "placeholder", "changeme", "xxx", "***",
        "dummy", "test_", "fake_", "todo", "replace_me", "<", "env:",
    )
    if len(low) < 4:
        return True
    if set(low) <= {"*", "x", "."}:
        return True
    return any(p in low for p in placeholders)


# ═════════════════════════════════════════════════════════════════════════════
# AGENT 1 — SYNTAX AGENT
# ═════════════════════════════════════════════════════════════════════════════

class SyntaxAgent:
    name = "Syntax Agent"
    icon = "🔍"

    def analyze(self, code: str, language: str) -> Dict[str, Any]:
        t0 = time.time()
        issues: List[Dict[str, Any]] = []
        lines = code.split("\n")

        if language == "python":
            self._check_python(code, lines, issues)
        elif language == "java":
            self._check_java(code, lines, issues)

        # Deduplicate within agent
        issues = _dedupe_issues(issues)
        score = _compute_agent_score(issues, crit_pen=25, warn_pen=8, info_pen=2)

        return {
            "agent": self.name,
            "icon": self.icon,
            "status": "completed",
            "elapsed_ms": int((time.time() - t0) * 1000),
            "score": score,
            "issues": issues,
            "summary": f"{len(issues)} syntax issue(s) detected.",
        }

    def _check_python(self, code: str, lines: List[str], issues: List[Dict[str, Any]]) -> None:
        # 1. Iterative / multi-error AST pass (up to 5 syntax errors by neutralizing bad lines)
        working_lines = list(lines)
        found_ast_lines = set()
        for _ in range(5):
            attempt = "\n".join(working_lines)
            try:
                ast.parse(attempt)
                break
            except IndentationError as e:
                ln = e.lineno or 1
                if ln not in found_ast_lines:
                    found_ast_lines.add(ln)
                    issues.append(make_issue(
                        "critical", ln,
                        f"IndentationError: {e.msg}",
                        "Align indentation consistently using 4 spaces per block.",
                        category="indentation",
                        replacement=self._suggest_python_line_fix(lines[ln - 1] if 0 < ln <= len(lines) else ""),
                    ))
                if 0 < ln <= len(working_lines):
                    working_lines[ln - 1] = "pass  # syntax_checked"
                else:
                    break
            except SyntaxError as e:
                ln = e.lineno or 1
                if ln not in found_ast_lines:
                    found_ast_lines.add(ln)
                    orig = lines[ln - 1] if 0 < ln <= len(lines) else ""
                    issues.append(make_issue(
                        "critical", ln,
                        f"SyntaxError: {e.msg}",
                        "Fix the invalid syntax, missing colon, bracket, or quote on this line.",
                        category="syntax",
                        replacement=self._suggest_python_line_fix(orig),
                    ))
                if 0 < ln <= len(working_lines):
                    # Preserve indentation of the neutralized line so outer blocks keep parsing
                    indent = re.match(r'^(\s*)', working_lines[ln - 1]).group(1)
                    working_lines[ln - 1] = f"{indent}pass  # syntax_checked"
                else:
                    break

        # 2. Structural delimiter & quotation mark scanner (catches unclosed (), [], {}, quotes)
        self._scan_delimiters(lines, issues, language="python")

        # 3. Line-level Python syntax checks (colons, indentation, bare except, Py2 print)
        block_kw = re.compile(r'^(\s*)(if|elif|else|for|while|def|async\s+def|class|try|except|finally|with)\b(.*)$')
        for idx, raw in enumerate(lines, 1):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue

            # Mixed tabs & spaces
            leading = raw[: len(raw) - len(raw.lstrip(" \t"))]
            if "\t" in leading and " " in leading:
                issues.append(make_issue(
                    "warning", idx,
                    "Mixed tabs and spaces in indentation.",
                    "Convert tabs to 4 spaces (PEP 8).",
                    category="indentation",
                    replacement=raw.replace("\t", "    "),
                ))
            elif leading and "\t" not in leading and len(leading) % 4 != 0:
                # Check if not inside multiline parens
                issues.append(make_issue(
                    "info", idx,
                    f"Non-standard indentation ({len(leading)} spaces; expected multiple of 4).",
                    "Use 4-space indentation blocks.",
                    category="indentation",
                ))

            # Missing colon on block header
            m = block_kw.match(raw)
            if m:
                code_part = stripped.split("#")[0].rstrip()
                # Ignore single-line comprehensions or ternary `if` expressions
                kw = m.group(2).split()[0]
                is_header = (
                    kw in ("def", "class", "elif", "else", "try", "except", "finally", "while", "with")
                    or (kw in ("if", "for") and re.match(rf'^{kw}\b', stripped))
                )
                if is_header and not code_part.endswith((":", "\\", "(", "[", "{", ",")):
                    # Check balanced parens on this line before flagging missing colon
                    if code_part.count("(") == code_part.count(")"):
                        issues.append(make_issue(
                            "critical", idx,
                            f"Missing colon `:` at end of `{kw}` statement.",
                            f"Add `:` at the end of line {idx}.",
                            category="missing_colon",
                            replacement=raw.rstrip() + ":",
                        ))

            # Bare except
            if re.match(r'^\s*except\s*:\s*(#.*)?$', raw):
                indent = re.match(r'^(\s*)', raw).group(1)
                issues.append(make_issue(
                    "warning", idx,
                    "Bare `except:` catches SystemExit and KeyboardInterrupt.",
                    "Specify `except Exception as e:`.",
                    category="syntax_hygiene",
                    replacement=f"{indent}except Exception as e:",
                ))

            # Python 2 print statement
            if re.match(r'^\s*print\s+["\'\w]', raw) and not re.match(r'^\s*print\s*\(', raw):
                indent = re.match(r'^(\s*)', raw).group(1)
                arg = raw.strip()[5:].strip()
                issues.append(make_issue(
                    "warning", idx,
                    "Python 2-style `print` statement is invalid in Python 3.",
                    "Use `print(...)` function syntax.",
                    category="invalid_statement",
                    replacement=f"{indent}print({arg})",
                ))

    def _check_java(self, code: str, lines: List[str], issues: List[Dict[str, Any]]) -> None:
        self._scan_delimiters(lines, issues, language="java")

        in_block_comment = False
        for idx, raw in enumerate(lines, 1):
            s = raw.strip()
            if "/*" in s and "*/" not in s:
                in_block_comment = True
                continue
            if in_block_comment:
                if "*/" in s:
                    in_block_comment = False
                continue
            if not s or s.startswith("//") or s.startswith("@"):
                continue

            # Missing semicolon check (improved to reduce false positives on multiline chains)
            code_part = s.split("//")[0].rstrip()
            if (
                code_part
                and not code_part.endswith((";", "{", "}", "(", ",", "+", "-", "*", "/", "&&", "||", ":", "?"))
                and not re.match(r'^(if|else|for|while|switch|try|catch|finally|public|private|protected|class|interface|enum|package)\b', code_part)
                and code_part.count("(") == code_part.count(")")
            ):
                issues.append(make_issue(
                    "critical", idx,
                    "Missing semicolon `;` at end of Java statement.",
                    f"Append `;` at the end of line {idx}.",
                    category="missing_semicolon",
                    replacement=raw.rstrip() + ";",
                ))

            # Unclosed string literal on single line
            cleaned = re.sub(r'\\.', '', code_part)
            if cleaned.count('"') % 2 != 0:
                issues.append(make_issue(
                    "critical", idx,
                    "Unclosed double-quoted string literal.",
                    "Add the missing closing `\"`.",
                    category="unclosed_quote",
                    replacement=raw.rstrip() + '"',
                ))

    def _scan_delimiters(self, lines: List[str], issues: List[Dict[str, Any]], language: str) -> None:
        stack: List[Tuple[str, int]] = []
        pairs = {"(": ")", "[": "]", "{": "}"}
        closing = {")": "(", "]": "[", "}": "{"}

        in_triple = None
        for idx, raw in enumerate(lines, 1):
            i = 0
            n = len(raw)
            in_str = None
            while i < n:
                ch = raw[i]
                if language == "python" and raw[i : i + 3] in ('"""', "'''"):
                    q3 = raw[i : i + 3]
                    if in_triple is None and in_str is None:
                        in_triple = q3
                    elif in_triple == q3:
                        in_triple = None
                    i += 3
                    continue
                if in_triple is not None:
                    i += 1
                    continue

                if in_str:
                    if ch == "\\":
                        i += 2
                        continue
                    if ch == in_str:
                        in_str = None
                    i += 1
                    continue

                # Comments
                if language == "python" and ch == "#":
                    break
                if language == "java" and raw[i : i + 2] == "//":
                    break

                if ch in ('"', "'"):
                    in_str = ch
                elif ch in pairs:
                    stack.append((ch, idx))
                elif ch in closing:
                    if not stack:
                        issues.append(make_issue(
                            "critical", idx,
                            f"Unmatched closing `{ch}` with no opening `{closing[ch]}`.",
                            f"Remove extra `{ch}` or add matching `{closing[ch]}`.",
                            category="unmatched_delimiter",
                        ))
                    else:
                        top, top_ln = stack[-1]
                        if top == closing[ch]:
                            stack.pop()
                        else:
                            issues.append(make_issue(
                                "critical", idx,
                                f"Mismatched delimiter: expected `{pairs[top]}` (opened on line {top_ln}), found `{ch}`.",
                                f"Replace `{ch}` with `{pairs[top]}`.",
                                category="unmatched_delimiter",
                            ))
                            stack.pop()
                i += 1

            if in_str is not None and language == "python":
                issues.append(make_issue(
                    "critical", idx,
                    f"Unclosed string literal ({in_str}).",
                    f"Close the string with `{in_str}`.",
                    category="unclosed_quote",
                    replacement=raw.rstrip() + in_str,
                ))

        for ch, ln in stack:
            issues.append(make_issue(
                "critical", ln,
                f"Unclosed `{ch}` opened on line {ln} (missing `{pairs[ch]}`).",
                f"Add matching closing `{pairs[ch]}`.",
                category="unmatched_delimiter",
            ))

    @staticmethod
    def _suggest_python_line_fix(line: str) -> str:
        s = line.rstrip()
        if not s:
            return s
        if re.match(r'^\s*(if|elif|else|for|while|def|class|try|except|finally|with)\b', s) and not s.endswith(":"):
            return s + ":"
        if s.count("(") > s.count(")"):
            return s + ")" * (s.count("(") - s.count(")"))
        return s


# ═════════════════════════════════════════════════════════════════════════════
# AGENT 2 — QUALITY AGENT (HIGH PRIORITY)
# ═════════════════════════════════════════════════════════════════════════════

class QualityAgent:
    name = "Quality Agent"
    icon = "📐"

    def analyze(self, code: str, language: str) -> Dict[str, Any]:
        t0 = time.time()
        issues: List[Dict[str, Any]] = []
        lines = code.split("\n")
        mode = "ast"

        if language == "python":
            mode = self._analyze_python(code, lines, issues)
        elif language == "java":
            mode = "structural"
            self._analyze_java(code, lines, issues)

        # Common checks
        self._check_line_lengths(lines, issues)
        self._check_duplicate_code_blocks(lines, issues, language)

        issues = _dedupe_issues(issues)
        score = _compute_agent_score(issues, crit_pen=18, warn_pen=7, info_pen=2)
        if mode == "fallback":
            # Never display 100/100 when AST parsing failed and fallback ran
            score = min(score, 85.0)

        return {
            "agent": self.name,
            "icon": self.icon,
            "status": "fallback" if mode == "fallback" else "completed",
            "mode": mode,
            "elapsed_ms": int((time.time() - t0) * 1000),
            "score": score,
            "issues": issues,
            "summary": f"{len(issues)} quality issue(s) detected ({mode} mode).",
        }

    def _analyze_python(self, code: str, lines: List[str], issues: List[Dict[str, Any]]) -> str:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            self._python_fallback(lines, issues)
            return "fallback"

        # 1. Unused imports
        imported: Dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = (alias.asname or alias.name.split(".")[0])
                    imported[name] = node.lineno
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        name = alias.asname or alias.name
                        imported[name] = node.lineno

        loaded_names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loaded_names.add(node.id)
            elif isinstance(node, ast.Attribute):
                # Walk root of attribute chain
                cur = node.value
                while isinstance(cur, ast.Attribute):
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    loaded_names.add(cur.id)

        for imp_name, ln in imported.items():
            if imp_name not in loaded_names:
                issues.append(make_issue(
                    "warning", ln,
                    f"Unused import `{imp_name}`.",
                    f"Remove unused import `{imp_name}`.",
                    category="unused_import",
                ))

        # 2. Unused variables (module & function scopes)
        assigned: Dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    for name_node in ast.walk(tgt):
                        if isinstance(name_node, ast.Name) and not name_node.id.startswith("_"):
                            assigned.setdefault(name_node.id, node.lineno)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if not node.target.id.startswith("_") and node.value is not None:
                    assigned.setdefault(node.target.id, node.lineno)

        for var_name, ln in assigned.items():
            if var_name not in loaded_names:
                issues.append(make_issue(
                    "warning", ln,
                    f"Unused variable `{var_name}` is assigned but never used.",
                    f"Remove `{var_name}` or prefix with `_` if intentional.",
                    category="unused_variable",
                ))

            # Naming convention check (snake_case for variables, allow UPPER_CASE constants)
            if not re.match(r'^(_*[a-z][a-z0-9_]*|[A-Z][A-Z0-9_]*)$', var_name):
                issues.append(make_issue(
                    "info", ln,
                    f"Variable `{var_name}` does not follow PEP 8 `snake_case` naming.",
                    f"Rename `{var_name}` to `snake_case` (or `UPPER_CASE` if constant).",
                    category="naming",
                ))

        # 3. Functions: complexity, length, docstrings, duplicate functions, unreachable code, naming
        fn_signatures: Dict[str, Tuple[str, int]] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Naming
                if not re.match(r'^_*[a-z][a-z0-9_]*$', node.name) and not (node.name.startswith("__") and node.name.endswith("__")):
                    issues.append(make_issue(
                        "info", node.lineno,
                        f"Function `{node.name}` should use `snake_case` naming.",
                        "Rename function to `snake_case` per PEP 8.",
                        category="naming",
                    ))

                # Long function
                fn_len = (node.end_lineno or node.lineno) - node.lineno + 1
                if fn_len > 50:
                    issues.append(make_issue(
                        "warning", node.lineno,
                        f"Function `{node.name}` is {fn_len} lines long (> 50).",
                        "Split into smaller single-purpose helper functions.",
                        category="complexity",
                    ))

                # Too many parameters
                n_params = len([a for a in node.args.args if a.arg != "self"])
                if n_params > 5:
                    issues.append(make_issue(
                        "warning", node.lineno,
                        f"Function `{node.name}` has {n_params} parameters (> 5).",
                        "Group related parameters into a dataclass or config dict.",
                        category="complexity",
                    ))

                # Cyclomatic complexity
                cc = _python_cyclomatic_complexity(node)
                if cc > 10:
                    issues.append(make_issue(
                        "warning", node.lineno,
                        f"Excessive cyclomatic complexity ({cc} > 10) in `{node.name}`.",
                        "Simplify branching, use early returns, or extract helpers.",
                        category="complexity",
                    ))

                # Deep nesting
                max_nest = _python_max_nesting(node)
                if max_nest > 4:
                    issues.append(make_issue(
                        "warning", node.lineno,
                        f"Deeply nested control flow (depth {max_nest} > 4) in `{node.name}`.",
                        "Use guard clauses / early returns to flatten nesting.",
                        category="complexity",
                    ))

                # Missing docstring
                has_doc = (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                )
                if not has_doc:
                    issues.append(make_issue(
                        "info", node.lineno,
                        f"Function `{node.name}` is missing a docstring.",
                        "Add a concise docstring describing its behavior.",
                        category="documentation",
                    ))

                # Duplicate function body detection
                body_dump = ast.dump(ast.Module(body=node.body, type_ignores=[]), include_attributes=False)
                # Normalize function name out of body_dump
                body_hash = hashlib.md5(body_dump.encode()).hexdigest()
                if body_hash in fn_signatures:
                    orig_name, orig_ln = fn_signatures[body_hash]
                    issues.append(make_issue(
                        "warning", node.lineno,
                        f"Duplicate function body: `{node.name}` has identical logic to `{orig_name}` (line {orig_ln}).",
                        "Consolidate into a single shared function.",
                        category="duplicate_code",
                    ))
                else:
                    fn_signatures[body_hash] = (node.name, node.lineno)

                # Missing exception handling around risky I/O / network / DB calls
                risky_names = {
                    "open", "read", "write", "connect", "execute", "executemany",
                    "get", "post", "put", "delete", "urlopen", "load", "loads", "dump",
                }
                has_try = any(isinstance(ch, ast.Try) for ch in ast.walk(node))
                if not has_try:
                    for ch in ast.walk(node):
                        if isinstance(ch, ast.Call):
                            fn = ch.func
                            fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                            if fname in risky_names:
                                issues.append(make_issue(
                                    "warning", ch.lineno,
                                    f"Risky I/O or network call `{fname}()` in `{node.name}` lacks try/except handling.",
                                    "Wrap I/O or network calls in `try ... except`.",
                                    category="error_handling",
                                ))
                                break

            # Class naming
            if isinstance(node, ast.ClassDef):
                if not re.match(r'^[A-Z][a-zA-Z0-9]*$', node.name):
                    issues.append(make_issue(
                        "info", node.lineno,
                        f"Class `{node.name}` should use `PascalCase` naming.",
                        "Rename class to `PascalCase` per PEP 8.",
                        category="naming",
                    ))

            # 4. Unreachable code after return/raise/break/continue
            if hasattr(node, "body") and isinstance(node.body, list):
                self._check_unreachable_block(node.body, issues)
            if hasattr(node, "orelse") and isinstance(node.orelse, list):
                self._check_unreachable_block(node.orelse, issues)

            # 5. Unnecessary conditions / loops
            if isinstance(node, ast.If):
                if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
                    issues.append(make_issue(
                        "warning", node.lineno,
                        f"Unnecessary constant condition `if {node.test.value}:`.",
                        "Remove the redundant conditional branch.",
                        category="unnecessary_condition",
                    ))
                if isinstance(node.test, ast.Compare) and any(
                    isinstance(c, ast.Constant) and isinstance(c.value, bool) for c in node.test.comparators
                ):
                    issues.append(make_issue(
                        "info", node.lineno,
                        "Redundant boolean comparison (`== True` or `== False`).",
                        "Use `if cond:` or `if not cond:` directly.",
                        category="unnecessary_condition",
                    ))

            if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is False:
                issues.append(make_issue(
                    "warning", node.lineno,
                    "Unnecessary loop `while False:` never executes.",
                    "Remove dead loop.",
                    category="unnecessary_loop",
                ))

            if isinstance(node, ast.For):
                if isinstance(node.iter, (ast.List, ast.Tuple, ast.Set)) and len(node.iter.elts) == 0:
                    issues.append(make_issue(
                        "warning", node.lineno,
                        "Unnecessary loop over an empty collection.",
                        "Remove the empty loop.",
                        category="unnecessary_loop",
                    ))
                # Nested loop check
                for ch in node.body:
                    for sub in ast.walk(ch):
                        if isinstance(sub, (ast.For, ast.While)):
                            issues.append(make_issue(
                                "warning", node.lineno,
                                "Nested loop detected — potential O(n^2) time complexity.",
                                "Consider using a set/dict lookup to reduce complexity.",
                                category="complexity",
                            ))
                            break

            # 6. Improper file handling: open() without `with`
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    # Check if this open() is inside a With.items
                    if not self._is_open_in_with(tree, node):
                        issues.append(make_issue(
                            "warning", node.lineno,
                            "Improper file handling: `open()` used without `with` context manager.",
                            "Use `with open(...) as f:` so the file is closed automatically.",
                            category="file_handling",
                        ))

            # 7. Potential runtime errors: division by zero
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                if isinstance(node.right, ast.Constant) and node.right.value == 0:
                    issues.append(make_issue(
                        "critical", node.lineno,
                        "Potential ZeroDivisionError: literal division/modulo by 0.",
                        "Guard divisor against zero before dividing.",
                        category="runtime_error",
                    ))

            # Mutable default argument
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in node.args.defaults:
                    if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                        issues.append(make_issue(
                            "warning", node.lineno,
                            f"Mutable default argument in `{node.name}`.",
                            "Use `None` as default and initialize inside the function.",
                            category="runtime_error",
                        ))

        return "ast"

    @staticmethod
    def _is_open_in_with(tree: ast.AST, target_call: ast.Call) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.context_expr is target_call:
                        return True
        return False

    @staticmethod
    def _check_unreachable_block(stmts: List[ast.stmt], issues: List[Dict[str, Any]]) -> None:
        terminators = (ast.Return, ast.Raise, ast.Break, ast.Continue)
        for i, stmt in enumerate(stmts[:-1]):
            if isinstance(stmt, terminators):
                next_stmt = stmts[i + 1]
                issues.append(make_issue(
                    "warning", next_stmt.lineno,
                    "Unreachable code detected after `return`/`raise`/`break`/`continue`.",
                    "Remove dead code or fix control flow.",
                    category="unreachable_code",
                ))
                break

    def _python_fallback(self, lines: List[str], issues: List[Dict[str, Any]]) -> None:
        """Fallback regex/line-based quality analysis when AST parsing fails."""
        issues.append(make_issue(
            "info", 0,
            "AST parsing failed due to syntax errors — running fallback quality analysis.",
            "Fix syntax errors to unlock full AST quality inspection.",
            category="fallback",
        ))
        for idx, raw in enumerate(lines, 1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if re.search(r'\bopen\s*\(', s) and not re.match(r'^with\b', s):
                issues.append(make_issue(
                    "warning", idx,
                    "Improper file handling: `open()` used without `with`.",
                    "Use `with open(...) as f:`.",
                    category="file_handling",
                ))
            if re.search(r'(?:/|//|%)\s*0\b', s):
                issues.append(make_issue(
                    "critical", idx,
                    "Potential ZeroDivisionError: division by zero.",
                    "Guard against zero divisor.",
                    category="runtime_error",
                ))
            if re.match(r'^if\s+(True|False)\s*:', s):
                issues.append(make_issue(
                    "warning", idx,
                    "Unnecessary constant condition.",
                    "Remove redundant `if True`/`if False`.",
                    category="unnecessary_condition",
                ))

    def _analyze_java(self, code: str, lines: List[str], issues: List[Dict[str, Any]]) -> None:
        declared: Dict[str, int] = {}
        for idx, raw in enumerate(lines, 1):
            s = raw.strip()
            if not s or s.startswith("//") or s.startswith("*"):
                continue

            # Empty catch block
            if re.search(r'catch\s*\([^)]+\)\s*\{\s*\}', s) or (
                idx > 1 and re.match(r'^\}$', s) and re.match(r'^\s*catch\s*\(', lines[idx - 2])
            ):
                issues.append(make_issue(
                    "warning", idx,
                    "Empty `catch` block silently swallows exceptions.",
                    "Log the error or rethrow a domain exception.",
                    category="error_handling",
                ))

            # System.out / System.err
            if "System.out.print" in s or "System.err.print" in s:
                issues.append(make_issue(
                    "info", idx,
                    "`System.out.println` used instead of structured logging.",
                    "Use SLF4J / `java.util.logging.Logger`.",
                    category="logging",
                ))

            # Division by zero
            if re.search(r'(?:/|%)\s*0\b', s) and not re.search(r'0\.\d', s):
                issues.append(make_issue(
                    "critical", idx,
                    "Potential ArithmeticException: division by zero.",
                    "Check divisor != 0 before dividing.",
                    category="runtime_error",
                ))

            # Unnecessary condition
            if re.search(r'\bif\s*\(\s*(true|false)\s*\)', s):
                issues.append(make_issue(
                    "warning", idx,
                    "Unnecessary constant condition `if (true/false)`.",
                    "Simplify conditional logic.",
                    category="unnecessary_condition",
                ))

            # Improper file/resource handling without try-with-resources
            if re.search(r'new\s+(FileInputStream|FileOutputStream|BufferedReader|FileReader|FileWriter|Scanner)\s*\(', s):
                # Check if previous/current line has `try (`
                ctx = (lines[idx - 2] if idx > 1 else "") + " " + s
                if "try (" not in ctx and "try(" not in ctx:
                    issues.append(make_issue(
                        "warning", idx,
                        "Resource opened without try-with-resources.",
                        "Use `try (var res = new ...) { ... }` to prevent resource leaks.",
                        category="file_handling",
                    ))

            # Local variable declarations for unused + naming check
            m = re.match(
                r'^(?:final\s+)?(?:int|long|double|float|boolean|char|String|var|List|Map|Set)\s+([a-zA-Z_]\w*)\s*[=;]',
                s,
            )
            if m:
                vname = m.group(1)
                declared[vname] = idx
                if not re.match(r'^[a-z][a-zA-Z0-9]*$', vname):
                    issues.append(make_issue(
                        "info", idx,
                        f"Variable `{vname}` does not follow Java `camelCase` convention.",
                        "Rename variable to `camelCase`.",
                        category="naming",
                    ))

            # Missing try-catch on risky Java calls
            if re.search(r'\b(executeQuery|executeUpdate|getConnection|readObject|Runtime\.getRuntime\(\)\.exec)\s*\(', s):
                # Look upward a few lines for `try` or `throws`
                window = "\n".join(lines[max(0, idx - 8) : idx])
                if "try" not in window and "throws" not in window:
                    issues.append(make_issue(
                        "warning", idx,
                        "Risky I/O/SQL/exec call without `try-catch` or `throws` declaration.",
                        "Wrap in `try { ... } catch (Exception e) { ... }`.",
                        category="error_handling",
                    ))

        # Unused variables in Java
        for vname, decl_ln in declared.items():
            used = any(
                i != decl_ln and re.search(rf'\b{re.escape(vname)}\b', ln)
                for i, ln in enumerate(lines, 1)
            )
            if not used:
                issues.append(make_issue(
                    "warning", decl_ln,
                    f"Unused variable `{vname}` is declared but never used.",
                    f"Remove `{vname}`.",
                    category="unused_variable",
                ))

    @staticmethod
    def _check_line_lengths(lines: List[str], issues: List[Dict[str, Any]]) -> None:
        for idx, raw in enumerate(lines, 1):
            if len(raw) > 120:
                issues.append(make_issue(
                    "info", idx,
                    f"Line exceeds 120 characters ({len(raw)} chars).",
                    "Wrap long lines for better readability.",
                    category="formatting",
                ))

    @staticmethod
    def _check_duplicate_code_blocks(lines: List[str], issues: List[Dict[str, Any]], language: str) -> None:
        """Detect repeated 3-line non-trivial blocks."""
        norm = []
        for idx, raw in enumerate(lines, 1):
            s = re.sub(r'\s+', ' ', raw.strip())
            if s and not _is_comment_or_blank(s, language) and s not in ("{", "}", "pass", "else:"):
                norm.append((idx, s))

        seen: Dict[Tuple[str, str, str], int] = {}
        reported = set()
        for i in range(len(norm) - 2):
            block = (norm[i][1], norm[i + 1][1], norm[i + 2][1])
            ln = norm[i][0]
            if block in seen:
                first_ln = seen[block]
                if ln not in reported and ln - first_ln >= 3:
                    reported.add(ln)
                    issues.append(make_issue(
                        "warning", ln,
                        f"Repeated code block detected (duplicates lines starting at line {first_ln}).",
                        "Extract repeated logic into a reusable helper function/method.",
                        category="duplicate_code",
                    ))
            else:
                seen[block] = ln


def _python_cyclomatic_complexity(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.ExceptHandler, ast.With, ast.IfExp)):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += len(child.values) - 1
    return cc


def _python_max_nesting(node: ast.AST, depth: int = 0) -> int:
    best = depth
    branch_types = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.Try)
    for child in ast.iter_child_nodes(node):
        next_d = depth + 1 if isinstance(child, branch_types) else depth
        best = max(best, _python_max_nesting(child, next_d))
    return best


# ═════════════════════════════════════════════════════════════════════════════
# AGENT 3 — SECURITY AGENT
# ═════════════════════════════════════════════════════════════════════════════

class SecurityAgent:
    name = "Security Agent"
    icon = "🔒"

    def analyze(self, code: str, language: str) -> Dict[str, Any]:
        t0 = time.time()
        issues: List[Dict[str, Any]] = []
        lines = code.split("\n")

        if language == "python":
            self._scan_python(code, lines, issues)
        elif language == "java":
            self._scan_java(lines, issues)

        issues = _dedupe_issues(issues)
        score = _compute_agent_score(issues, crit_pen=25, warn_pen=12, info_pen=3)

        return {
            "agent": self.name,
            "icon": self.icon,
            "status": "completed",
            "elapsed_ms": int((time.time() - t0) * 1000),
            "score": score,
            "issues": issues,
            "summary": f"{len(issues)} security issue(s) detected.",
        }

    def _scan_python(self, code: str, lines: List[str], issues: List[Dict[str, Any]]) -> None:
        # 1. Line-based rules (skip comments)
        for idx, raw in enumerate(lines, 1):
            if _is_comment_or_blank(raw, "python"):
                continue
            code_part = raw.split("#")[0]

            # Hardcoded credentials (with false-positive reduction)
            m_sec = re.search(
                r'(?i)\b(password|passwd|pwd|secret|api_key|apikey|access_token|auth_token|private_key)\s*=\s*(["\'])([^"\']+)\2',
                code_part,
            )
            if m_sec and not _is_placeholder_secret(m_sec.group(3)):
                var_name = m_sec.group(1)
                issues.append(make_issue(
                    "critical", idx,
                    f"Hardcoded secret in `{var_name}`.",
                    "Load secrets from environment variables instead of hardcoding.",
                    category="hardcoded_secret",
                    replacement=f'{var_name} = os.getenv("{var_name.upper()}")',
                ))

            # Unsafe eval() / exec() (ignore ast.literal_eval)
            if re.search(r'(?<!literal_)\beval\s*\(', code_part) and "ast.literal_eval" not in code_part:
                issues.append(make_issue(
                    "critical", idx,
                    "Unsafe `eval()` allows arbitrary code execution.",
                    "Replace `eval()` with `ast.literal_eval()` for literals or explicit parsing.",
                    category="code_injection",
                    replacement=re.sub(r'\beval\s*\(', 'ast.literal_eval(', raw),
                ))
            if re.search(r'\bexec\s*\(', code_part) and ".execute" not in code_part:
                issues.append(make_issue(
                    "critical", idx,
                    "Unsafe `exec()` executes arbitrary Python code.",
                    "Remove `exec()` and use structured dispatch or functions.",
                    category="code_injection",
                ))

            # Command injection
            if re.search(r'subprocess\.\w+\(.*shell\s*=\s*True', code_part):
                issues.append(make_issue(
                    "critical", idx,
                    "Command injection risk: `subprocess` called with `shell=True`.",
                    "Pass command as a list of arguments and set `shell=False`.",
                    category="command_injection",
                    replacement=raw.replace("shell=True", "shell=False"),
                ))
            if re.search(r'\bos\.(system|popen)\s*\(', code_part):
                issues.append(make_issue(
                    "critical", idx,
                    "Command injection risk via `os.system()`/`os.popen()`.",
                    "Use `subprocess.run([...], shell=False, check=True)`.",
                    category="command_injection",
                    replacement="# Use: subprocess.run(['cmd', arg], shell=False, check=True)",
                ))

            # Insecure password storage & weak encryption/hashing
            if re.search(r'(?i)(hashlib\.(md5|sha1)\b|\b(MD5|SHA1)\.new\()', code_part):
                is_pw = any(k in code_part.lower() for k in ("pass", "pwd", "secret", "auth"))
                issues.append(make_issue(
                    "critical" if is_pw else "warning", idx,
                    "Insecure cryptographic hash (MD5/SHA1)" + (" used for password storage." if is_pw else "."),
                    "Use `bcrypt`/`argon2` for passwords or `hashlib.sha256()` for checksums.",
                    category="weak_crypto",
                    replacement=re.sub(r'hashlib\.(md5|sha1)', 'hashlib.sha256', raw, flags=re.IGNORECASE),
                ))
            if re.search(r'(?i)\b(DES|ARC4|RC4|Blowfish|MODE_ECB)\b', code_part):
                issues.append(make_issue(
                    "critical", idx,
                    "Weak encryption algorithm or ECB mode detected.",
                    "Use AES-GCM (`AES.MODE_GCM`) or Fernet authenticated encryption.",
                    category="weak_crypto",
                ))
            if re.search(r'(?i)password\s*==\s*["\']|["\']\s*==\s*password|user_password\s*==\s*stored_password', code_part):
                issues.append(make_issue(
                    "warning", idx,
                    "Plaintext password comparison detected (insecure storage / timing leak).",
                    "Hash passwords with bcrypt/argon2 and verify with `hmac.compare_digest` or `bcrypt.checkpw`.",
                    category="insecure_password",
                ))

            # Unsafe deserialization
            if re.search(r'\bpickle\.(load|loads)\s*\(', code_part) or re.search(r'\bmarshal\.(load|loads)\s*\(', code_part):
                issues.append(make_issue(
                    "critical", idx,
                    "Unsafe deserialization (`pickle`/`marshal`) can execute arbitrary code.",
                    "Use `json.load()` / `json.loads()` for untrusted data.",
                    category="deserialization",
                    replacement=re.sub(r'\b(pickle|marshal)\.(loads?)', r'json.\2', raw),
                ))
            if re.search(r'\byaml\.load\s*\(', code_part) and "SafeLoader" not in code_part:
                issues.append(make_issue(
                    "critical", idx,
                    "Unsafe `yaml.load()` without `SafeLoader` allows RCE.",
                    "Use `yaml.safe_load(...)`.",
                    category="deserialization",
                    replacement=raw.replace("yaml.load(", "yaml.safe_load("),
                ))

            # Path traversal
            if re.search(r'\bopen\s*\([^)]*(\+|f["\']|\.format\(|request\.|user_|input)', code_part) or "../" in code_part:
                issues.append(make_issue(
                    "warning", idx,
                    "Potential path traversal vulnerability in file path construction.",
                    "Resolve with `Path(base_dir).resolve()` and verify it stays inside `base_dir`.",
                    category="path_traversal",
                ))

            # SSL verify=False
            if re.search(r'verify\s*=\s*False', code_part):
                issues.append(make_issue(
                    "critical", idx,
                    "TLS/SSL certificate verification disabled (`verify=False`).",
                    "Remove `verify=False` so certificates are validated.",
                    category="tls",
                    replacement=re.sub(r',?\s*verify\s*=\s*False', '', raw),
                ))

            # SQL injection via .format() or string concat
            if re.search(r'(?i)(SELECT|INSERT|UPDATE|DELETE|DROP)\b.*(\+|\.format\s*\()', code_part):
                issues.append(make_issue(
                    "critical", idx,
                    "SQL injection vulnerability via string concatenation or `.format()`.",
                    "Use parameterized queries: `cursor.execute('SELECT ... WHERE id = ?', (val,))`.",
                    category="sql_injection",
                ))

        # 2. AST-based f-string SQL injection detection
        try:
            tree = ast.parse(code)
            sql_kws = ("SELECT ", "INSERT ", "UPDATE ", "DELETE ", "DROP ")
            for node in ast.walk(tree):
                if isinstance(node, ast.JoinedStr):
                    txt = "".join(
                        v.value for v in node.values
                        if isinstance(v, ast.Constant) and isinstance(v.value, str)
                    ).upper()
                    has_interp = any(isinstance(v, ast.FormattedValue) for v in node.values)
                    if has_interp and any(kw in txt for kw in sql_kws):
                        issues.append(make_issue(
                            "critical", node.lineno,
                            "SQL injection vulnerability via f-string interpolation.",
                            "Replace f-string SQL with parameterized placeholders (`?` or `%s`).",
                            category="sql_injection",
                            replacement='# cursor.execute("SELECT * FROM table WHERE col = ?", (param,))',
                        ))
        except SyntaxError:
            pass

    def _scan_java(self, lines: List[str], issues: List[Dict[str, Any]]) -> None:
        for idx, raw in enumerate(lines, 1):
            if _is_comment_or_blank(raw, "java"):
                continue
            code_part = raw.split("//")[0]

            # Hardcoded credentials
            m_sec = re.search(r'(?i)\b(password|passwd|secret|apiKey|authToken|privateKey)\s*=\s*"([^"]+)"', code_part)
            if m_sec and not _is_placeholder_secret(m_sec.group(2)):
                vname = m_sec.group(1)
                issues.append(make_issue(
                    "critical", idx,
                    f"Hardcoded secret in `{vname}`.",
                    "Use `System.getenv(...)` or a secrets manager.",
                    category="hardcoded_secret",
                    replacement=re.sub(r'"[^"]+"', f'System.getenv("{vname.upper()}")', raw),
                ))

            # SQL injection (skip PreparedStatement with `?`)
            if re.search(r'(?i)(executeQuery|executeUpdate|execute|String\.format)\s*\(.*(SELECT|INSERT|UPDATE|DELETE|DROP)\b.*(\+|String\.format)', code_part):
                issues.append(make_issue(
                    "critical", idx,
                    "SQL injection vulnerability via concatenated SQL string.",
                    "Use `PreparedStatement` with `?` bind parameters.",
                    category="sql_injection",
                    replacement='PreparedStatement ps = conn.prepareStatement("SELECT * FROM users WHERE id = ?");',
                ))

            # Command injection
            if re.search(r'Runtime\.getRuntime\(\)\.exec\s*\(', code_part):
                issues.append(make_issue(
                    "critical", idx,
                    "Command injection risk via `Runtime.getRuntime().exec()`.",
                    "Use `ProcessBuilder` with an explicit argument list and input validation.",
                    category="command_injection",
                ))

            # Weak crypto
            if re.search(r'MessageDigest\.getInstance\s*\(\s*"(MD5|SHA-?1)"', code_part, re.IGNORECASE) or re.search(r'Cipher\.getInstance\s*\(\s*"(DES|DESede|RC4|AES/ECB)', code_part, re.IGNORECASE):
                issues.append(make_issue(
                    "critical", idx,
                    "Weak cryptographic algorithm or ECB mode detected.",
                    "Use `SHA-256`, `BCryptPasswordEncoder`, or `AES/GCM/NoPadding`.",
                    category="weak_crypto",
                ))

            # Path traversal
            if re.search(r'new\s+File\s*\([^)]*\+', code_part) or "../" in code_part:
                issues.append(make_issue(
                    "warning", idx,
                    "Potential path traversal vulnerability in `new File(...)`.",
                    "Normalize with `.toPath().normalize().startsWith(baseDir)`.",
                    category="path_traversal",
                ))

            # Unsafe deserialization
            if "ObjectInputStream" in code_part:
                issues.append(make_issue(
                    "critical", idx,
                    "Unsafe Java deserialization via `ObjectInputStream`.",
                    "Use JSON (Jackson/Gson) or configure an `ObjectInputFilter`.",
                    category="deserialization",
                ))


# ═════════════════════════════════════════════════════════════════════════════
# EXTERNAL TOOL INTEGRATIONS (OPTIONAL GRACEFUL HOOKS)
# ═════════════════════════════════════════════════════════════════════════════

def check_external_tools() -> Dict[str, bool]:
    return {
        "python_ast": True,
        "ruff": shutil.which("ruff") is not None,
        "bandit": shutil.which("bandit") is not None,
        "java_parser": shutil.which("javac") is not None,
        "pmd": shutil.which("pmd") is not None,
        "checkstyle": shutil.which("checkstyle") is not None,
    }


def run_optional_python_tools(code: str) -> List[Dict[str, Any]]:
    """Run ruff/bandit if installed in the environment; silently skip if absent."""
    extra: List[Dict[str, Any]] = []
    if not shutil.which("ruff") and not shutil.which("bandit"):
        return extra

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_path = tf.name

    try:
        if shutil.which("ruff"):
            res = subprocess.run(["ruff", "check", "--output-format=json", tmp_path], capture_output=True, text=True, timeout=5)
            if res.stdout.strip().startswith("["):
                for item in json.loads(res.stdout):
                    extra.append(make_issue(
                        "warning", item.get("location", {}).get("row", 1),
                        f"[Ruff {item.get('code','')}] {item.get('message','')}",
                        "Fix Ruff lint finding.", category="ruff",
                    ))
        if shutil.which("bandit"):
            res = subprocess.run(["bandit", "-f", "json", "-q", tmp_path], capture_output=True, text=True, timeout=5)
            if res.stdout.strip().startswith("{"):
                for item in json.loads(res.stdout).get("results", []):
                    sev = "critical" if item.get("issue_severity") == "HIGH" else "warning"
                    extra.append(make_issue(
                        sev, item.get("line_number", 1),
                        f"[Bandit {item.get('test_id','')}] {item.get('issue_text','')}",
                        "Review Bandit security finding.", category="bandit",
                    ))
    except Exception:
        pass
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return extra


# ═════════════════════════════════════════════════════════════════════════════
# AUTO-FIXER (SAFE CODE CORRECTIONS + DIFF)
# ═════════════════════════════════════════════════════════════════════════════

class AutoFixer:
    """Applies safe, deterministic automated fixes and produces line-by-line diffs."""

    @staticmethod
    def fix(code: str, language: str) -> Dict[str, Any]:
        orig_lines = code.split("\n")
        fixed_lines = list(orig_lines)
        applied_fixes: List[Dict[str, Any]] = []

        if language == "python":
            block_kw = re.compile(r'^(\s*)(if|elif|else|for|while|def|class|try|except|finally|with)\b')
            for i, ln in enumerate(fixed_lines):
                new_ln = ln
                # 1. Tabs -> 4 spaces
                if "\t" in new_ln:
                    leading = new_ln[: len(new_ln) - len(new_ln.lstrip(" \t"))]
                    if leading:
                        new_ln = leading.replace("\t", "    ") + new_ln.lstrip(" \t")

                # 2. Missing colon on block headers
                s = new_ln.strip()
                if block_kw.match(new_ln) and s and not s.startswith("#"):
                    code_part = s.split("#")[0].rstrip()
                    kw = block_kw.match(new_ln).group(2)
                    is_hdr = kw in ("def", "class", "elif", "else", "try", "except", "finally", "while", "with") or re.match(rf'^{kw}\b', s)
                    if is_hdr and not code_part.endswith((":", "\\", "(", "[", "{", ",")) and code_part.count("(") == code_part.count(")"):
                        new_ln = new_ln.rstrip() + ":"

                # 3. Bare except -> except Exception as e:
                if re.match(r'^\s*except\s*:\s*$', new_ln):
                    indent = re.match(r'^(\s*)', new_ln).group(1)
                    new_ln = f"{indent}except Exception as e:"

                # 4. Python 2 print statement -> print(...)
                if re.match(r'^\s*print\s+["\'\w]', new_ln) and not re.match(r'^\s*print\s*\(', new_ln):
                    indent = re.match(r'^(\s*)', new_ln).group(1)
                    arg = new_ln.strip()[5:].strip()
                    new_ln = f"{indent}print({arg})"

                # 5. == None / != None -> is None / is not None
                new_ln = re.sub(r'==\s*None\b', 'is None', new_ln)
                new_ln = re.sub(r'!=\s*None\b', 'is not None', new_ln)

                # 6. Safe security replacements
                if "ast.literal_eval" not in new_ln and re.search(r'(?<!literal_)\beval\s*\(', new_ln):
                    new_ln = re.sub(r'\beval\s*\(', 'ast.literal_eval(', new_ln)
                new_ln = re.sub(r'hashlib\.(md5|sha1)\b', 'hashlib.sha256', new_ln, flags=re.IGNORECASE)
                if "yaml.load(" in new_ln and "SafeLoader" not in new_ln:
                    new_ln = new_ln.replace("yaml.load(", "yaml.safe_load(")
                new_ln = re.sub(r',?\s*verify\s*=\s*False', '', new_ln)
                new_ln = re.sub(r'\bpickle\.(loads?)', r'json.\1', new_ln)

                # Strip trailing whitespace
                new_ln = new_ln.rstrip()

                if new_ln != ln:
                    applied_fixes.append({"line": i + 1, "before": ln, "after": new_ln})
                    fixed_lines[i] = new_ln

            # Ensure `import ast` / `import json` if newly introduced
            fixed_text = "\n".join(fixed_lines)
            prepend = []
            if "ast.literal_eval(" in fixed_text and not re.search(r'^\s*import\s+ast\b', fixed_text, re.M):
                prepend.append("import ast")
            if "json.load" in fixed_text and not re.search(r'^\s*import\s+json\b', fixed_text, re.M):
                prepend.append("import json")
            if prepend:
                fixed_lines = prepend + fixed_lines
                for idx_p, p_ln in enumerate(prepend, 1):
                    applied_fixes.insert(0, {"line": idx_p, "before": "", "after": p_ln})

        elif language == "java":
            for i, ln in enumerate(fixed_lines):
                new_ln = ln.rstrip()
                s = new_ln.strip()
                code_part = s.split("//")[0].rstrip()
                if (
                    code_part
                    and not code_part.startswith(("//", "/*", "*", "@"))
                    and not code_part.endswith((";", "{", "}", "(", ",", "+", "-", "*", "/", "&&", "||", ":", "?"))
                    and not re.match(r'^(if|else|for|while|switch|try|catch|finally|public|private|protected|class|interface|enum|package)\b', code_part)
                    and code_part.count("(") == code_part.count(")")
                ):
                    new_ln = new_ln + ";"

                if re.search(r'MessageDigest\.getInstance\s*\(\s*"(MD5|SHA-?1)"', new_ln, re.IGNORECASE):
                    new_ln = re.sub(r'"(MD5|SHA-?1)"', '"SHA-256"', new_ln, flags=re.IGNORECASE)

                if new_ln != ln:
                    applied_fixes.append({"line": i + 1, "before": ln, "after": new_ln})
                    fixed_lines[i] = new_ln

        corrected_code = "\n".join(fixed_lines)
        changed_lines = [f["line"] for f in applied_fixes]

        return {
            "original_code": code,
            "corrected_code": corrected_code,
            "fixes_applied": len(applied_fixes),
            "changed_lines": changed_lines,
            "changes": applied_fixes,
        }


# ═════════════════════════════════════════════════════════════════════════════
# SCORING & DEDUPLICATION
# ═════════════════════════════════════════════════════════════════════════════

def _compute_agent_score(issues: List[Dict[str, Any]], crit_pen: int = 20, warn_pen: int = 8, info_pen: int = 2) -> float:
    penalty = 0
    for iss in issues:
        sev = iss.get("severity", "info")
        if sev == "critical":
            penalty += crit_pen
        elif sev == "warning":
            penalty += warn_pen
        else:
            penalty += info_pen
    return float(max(0, min(100, 100 - penalty)))


def _dedupe_issues(issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for iss in issues:
        key = (iss["line"], iss.get("category", ""), iss["message"][:50].lower())
        if key not in seen:
            seen.add(key)
            out.append(iss)
    return out


def grade_label(score: float) -> str:
    if score >= 90:
        return "Excellent"
    if score >= 75:
        return "Good"
    if score >= 55:
        return "Fair"
    if score >= 35:
        return "Poor"
    return "Critical"


# ═════════════════════════════════════════════════════════════════════════════
# COORDINATOR AGENT (PARALLEL EXECUTION + FAULT ISOLATION)
# ═════════════════════════════════════════════════════════════════════════════

class CoordinatorAgent:
    def __init__(self):
        self.agents = [
            (SyntaxAgent(), 0.35),
            (QualityAgent(), 0.35),
            (SecurityAgent(), 0.30),
        ]

    def run(self, code: str, language: str, filename: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.time()
        detected_lang, confidence, detect_reason = detect_language(code, filename)
        target_lang = detected_lang if language == "auto" else language.lower()

        agent_results: Dict[str, Dict[str, Any]] = {}
        failed_agents: List[str] = []

        # Execute all agents in parallel with independent fault isolation
        with ThreadPoolExecutor(max_workers=3) as pool:
            future_map = {
                pool.submit(self._safe_run_agent, ag, code, target_lang): ag.name
                for ag, _ in self.agents
            }
            for fut in as_completed(future_map):
                ag_name = future_map[fut]
                res = fut.result()
                agent_results[ag_name] = res
                if res["status"] == "failed":
                    failed_agents.append(ag_name)

        ordered_agents = [agent_results[ag.name] for ag, _ in self.agents]

        # Combine & deduplicate findings across all agents
        combined: List[Dict[str, Any]] = []
        for res in ordered_agents:
            for iss in res["issues"]:
                item = dict(iss)
                item["agent"] = res["agent"]
                combined.append(item)

        # Deduplicate cross-agent findings by (line, category/prefix)
        deduped: List[Dict[str, Any]] = []
        seen_keys = set()
        for item in combined:
            k = (item["line"], re.sub(r'[^a-z0-9]', '', item["message"][:40].lower()))
            if k not in seen_keys:
                seen_keys.add(k)
                deduped.append(item)

        sev_order = {"critical": 0, "warning": 1, "info": 2}
        deduped.sort(key=lambda x: (sev_order.get(x["severity"], 9), x["line"]))

        # Weighted score calculation
        total_w = sum(w for ag, w in self.agents if agent_results[ag.name]["status"] != "failed")
        if total_w > 0:
            raw_final = sum(
                agent_results[ag.name]["score"] * w
                for ag, w in self.agents
                if agent_results[ag.name]["status"] != "failed"
            ) / total_w
        else:
            raw_final = 0.0

        final_score = round(max(0.0, min(100.0, raw_final)), 1)

        # Avoid misleading final scores when critical security vulnerabilities exist
        sec_criticals = sum(
            1 for iss in agent_results["Security Agent"]["issues"]
            if iss["severity"] == "critical"
        )
        score_capped_reason = None
        if sec_criticals > 0 and final_score > 59.0:
            final_score = 59.0
            score_capped_reason = f"Score capped at 59.0 due to {sec_criticals} critical security vulnerability(ies)."

        analysis_status = "incomplete" if failed_agents else (
            "partial" if any(r["status"] == "fallback" for r in ordered_agents) else "complete"
        )

        # Generate auto-fix preview
        fix_preview = AutoFixer.fix(code, target_lang)

        return {
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().isoformat(),
            "language": target_lang,
            "detected_language": detected_lang,
            "language_confidence": round(confidence, 2),
            "language_reason": detect_reason,
            "code_lines": len(code.split("\n")),
            "elapsed_ms": int((time.time() - t0) * 1000),
            "analysis_status": analysis_status,
            "failed_agents": failed_agents,
            "score_capped_reason": score_capped_reason,
            "final_score": final_score,
            "grade": grade_label(final_score),
            "agents": ordered_agents,
            "all_issues": deduped,
            "autofix": fix_preview,
            "tools": check_external_tools(),
            "stats": {
                "total": len(deduped),
                "critical": sum(1 for i in deduped if i["severity"] == "critical"),
                "warning": sum(1 for i in deduped if i["severity"] == "warning"),
                "info": sum(1 for i in deduped if i["severity"] == "info"),
            },
        }

    @staticmethod
    def _safe_run_agent(agent: Any, code: str, language: str) -> Dict[str, Any]:
        try:
            return agent.analyze(code, language)
        except Exception as exc:
            return {
                "agent": agent.name,
                "icon": agent.icon,
                "status": "failed",
                "elapsed_ms": 0,
                "score": 0.0,
                "issues": [make_issue("critical", 0, f"{agent.name} encountered an internal error: {exc}", "Retry or check input.", "agent_error")],
                "summary": f"Analysis failed: {exc}",
            }
