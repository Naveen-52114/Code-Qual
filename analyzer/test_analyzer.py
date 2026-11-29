"""
Comprehensive pytest suite for CODE QUAL v3.0
Covers:
  - Valid & invalid Python / Java programs
  - Independent agent unit tests (Syntax, Quality, Security)
  - Coordinator parallel execution, fault isolation, deduplication, scoring cap
  - AutoFixer & re-analysis score improvement
  - Large code files (2000+ lines)
  - Empty files & unsupported language formats
  - Detection accuracy & false-positive rate benchmark
  - Safety guarantee: uploaded code is never executed
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

from agents import (
    SyntaxAgent,
    QualityAgent,
    SecurityAgent,
    AutoFixer,
    CoordinatorAgent,
    detect_language,
)
from main import app

client = TestClient(app)


# ─── 1. Syntax Agent Tests ───────────────────────────────────────────────────

def test_syntax_valid_python():
    code = "def add(a: int, b: int) -> int:\n    return a + b\n"
    res = SyntaxAgent().analyze(code, "python")
    assert res["status"] == "completed"
    assert res["score"] == 100.0
    assert len(res["issues"]) == 0


def test_syntax_invalid_python_multiple_errors():
    code = (
        "def broken(x)\n"
        "    if x > 0\n"
        "        print 'hi'\n"
        "        y = (1 + 2\n"
    )
    res = SyntaxAgent().analyze(code, "python")
    assert res["score"] < 60.0
    assert len(res["issues"]) >= 3
    lines_flagged = {iss["line"] for iss in res["issues"]}
    assert 1 in lines_flagged
    assert 2 in lines_flagged


def test_syntax_unclosed_quote_and_delimiter():
    code = 'x = "unclosed string\ny = [1, 2, 3\n'
    res = SyntaxAgent().analyze(code, "python")
    cats = {iss["category"] for iss in res["issues"]}
    assert "unclosed_quote" in cats or "syntax" in cats
    assert "unmatched_delimiter" in cats or "syntax" in cats


def test_syntax_valid_java():
    code = (
        "public class Hello {\n"
        "    public static void main(String[] args) {\n"
        "        int x = 1;\n"
        "    }\n"
        "}\n"
    )
    res = SyntaxAgent().analyze(code, "java")
    assert res["score"] == 100.0
    assert len(res["issues"]) == 0


def test_syntax_invalid_java_missing_semicolon_and_brace():
    code = (
        "public class Broken {\n"
        "    public void run() {\n"
        "        int x = 10\n"
        "    }\n"
    )
    res = SyntaxAgent().analyze(code, "java")
    cats = {iss["category"] for iss in res["issues"]}
    assert "missing_semicolon" in cats
    assert "unmatched_delimiter" in cats
    assert res["score"] < 70.0


# ─── 2. Quality Agent Tests ──────────────────────────────────────────────────

def test_quality_detects_unused_var_import_unreachable_div0_file():
    code = (
        "import json\n"
        "\n"
        "def bad_func(x):\n"
        "    unused_val = 99\n"
        "    f = open('file.txt')\n"
        "    data = f.read()\n"
        "    if True:\n"
        "        z = 10 / 0\n"
        "    return data\n"
        "    dead = 1\n"
    )
    res = QualityAgent().analyze(code, "python")
    cats = {iss["category"] for iss in res["issues"]}
    assert "unused_import" in cats
    assert "unused_variable" in cats
    assert "file_handling" in cats
    assert "unnecessary_condition" in cats
    assert "runtime_error" in cats
    assert "unreachable_code" in cats
    assert "error_handling" in cats


def test_quality_fallback_when_ast_fails_never_returns_100():
    bad_syntax = "def f(\n    f = open('a.txt')\n    x = 5 / 0\n"
    res = QualityAgent().analyze(bad_syntax, "python")
    assert res["mode"] == "fallback"
    assert res["status"] == "fallback"
    assert res["score"] < 100.0


def test_quality_duplicate_functions():
    code = (
        "def fn_a(x: int) -> int:\n"
        "    \"\"\"Doc.\"\"\"\n"
        "    return x * 2 + 1\n"
        "\n"
        "def fn_b(x: int) -> int:\n"
        "    \"\"\"Doc.\"\"\"\n"
        "    return x * 2 + 1\n"
    )
    res = QualityAgent().analyze(code, "python")
    assert any(iss["category"] == "duplicate_code" for iss in res["issues"])


# ─── 3. Security Agent Tests ─────────────────────────────────────────────────

def test_security_detects_all_major_python_vulns():
    code = (
        "import pickle, hashlib, subprocess, yaml\n"
        'API_KEY = "real-secret-token-987654"\n'
        'q = f"SELECT * FROM users WHERE id = {uid}"\n'
        "eval(user_input)\n"
        "subprocess.run(cmd, shell=True)\n"
        "h = hashlib.md5(password.encode()).hexdigest()\n"
        "obj = pickle.loads(raw)\n"
        "cfg = yaml.load(data)\n"
        'p = open("../etc/passwd")\n'
    )
    res = SecurityAgent().analyze(code, "python")
    cats = {iss["category"] for iss in res["issues"]}
    assert "hardcoded_secret" in cats
    assert "sql_injection" in cats
    assert "code_injection" in cats
    assert "command_injection" in cats
    assert "weak_crypto" in cats
    assert "deserialization" in cats
    assert "path_traversal" in cats
    assert all(iss["replacement"] or iss["suggestion"] for iss in res["issues"])


def test_security_reduces_false_positives_on_safe_code():
    safe_code = (
        "# password = 'not a real secret in comment'\n"
        'API_KEY = "your_placeholder_key"\n'
        "import ast, yaml, hashlib\n"
        "val = ast.literal_eval('123')\n"
        "cfg = yaml.safe_load('a: 1')\n"
        "digest = hashlib.sha256(b'hello').hexdigest()\n"
    )
    res = SecurityAgent().analyze(safe_code, "python")
    assert len(res["issues"]) == 0
    assert res["score"] == 100.0


# ─── 4. Coordinator, Fault Isolation & Scoring Cap ───────────────────────────

def test_coordinator_fault_isolation_and_incomplete_status():
    coord = CoordinatorAgent()
    with patch.object(QualityAgent, "analyze", side_effect=RuntimeError("boom")):
        res = coord.run("def ok() -> int:\n    \"\"\"Doc.\"\"\"\n    return 1\n", "python")
    assert res["analysis_status"] == "incomplete"
    assert "Quality Agent" in res["failed_agents"]
    # Other agents still succeeded
    agent_map = {a["agent"]: a for a in res["agents"]}
    assert agent_map["Syntax Agent"]["status"] == "completed"
    assert agent_map["Security Agent"]["status"] == "completed"


def test_scoring_cap_when_critical_security_exists():
    code = 'API_KEY = "super-secret-value-12345"\n'
    res = CoordinatorAgent().run(code, "python")
    assert res["final_score"] <= 59.0
    assert res["score_capped_reason"] is not None


# ─── 5. AutoFixer & Reanalysis ───────────────────────────────────────────────

def test_autofixer_fixes_and_improves_score():
    bad = (
        "def greet(name)\n"
        "    if name == None\n"
        "        print 'hi'\n"
        "    x = eval('1+1')\n"
    )
    before = CoordinatorAgent().run(bad, "python")
    fixed = AutoFixer.fix(bad, "python")
    assert fixed["fixes_applied"] >= 3
    after = CoordinatorAgent().run(fixed["corrected_code"], "python")
    assert after["final_score"] > before["final_score"]


# ─── 6. API Endpoints, Empty Files, Unsupported Formats & Large Files ────────

def test_api_empty_and_unsupported():
    r_empty = client.post("/analyze", json={"code": "   ", "language": "python"})
    assert r_empty.status_code == 400

    r_unsup = client.post("/analyze", json={"code": "puts 'hi'", "language": "ruby"})
    assert r_unsup.status_code == 400


def test_api_auto_language_detection():
    r = client.post("/detect-language", json={"code": "public class Main { public static void main(String[] a) {} }"})
    assert r.status_code == 200
    assert r.json()["language"] == "java"


def test_large_file_performance():
    lines = ["def fn_" + str(i) + "(x: int) -> int:\n    \"\"\"Doc.\"\"\"\n    return x + " + str(i) for i in range(700)]
    big_code = "\n".join(lines)  # 2100 lines
    res = CoordinatorAgent().run(big_code, "python")
    assert res["code_lines"] == len(big_code.split("\n"))
    assert res["elapsed_ms"] < 5000


# ─── 7. Safety: Uploaded Code Must Never Be Executed ─────────────────────────

def test_uploaded_code_not_executed(tmp_path):
    marker = tmp_path / "should_not_exist.txt"
    malicious = f"open({str(marker)!r}, 'w').write('executed')\nraise SystemExit(99)\n"
    res = client.post("/analyze", json={"code": malicious, "language": "python", "save_history": False})
    assert res.status_code == 200
    assert not marker.exists()


# ─── 8. Accuracy & False-Positive Rate Measurement ───────────────────────────

def test_detection_accuracy_and_false_positive_rate():
    positives = [
        ("python", 'API_KEY = "real-secret-9911"'),
        ("python", 'q = f"SELECT * FROM t WHERE id={x}"'),
        ("python", "eval(user_data)"),
        ("python", "subprocess.run(c, shell=True)"),
        ("java", 'Statement s = c.createStatement(); s.executeQuery("SELECT * FROM u WHERE id=" + id);'),
    ]
    negatives = [
        ("python", "def add(a: int, b: int) -> int:\n    \"\"\"Add.\"\"\"\n    return a + b\n"),
        ("python", "# eval(x) in comment\nimport ast\nx = ast.literal_eval('1')\n"),
        ("java", "public class Ok {\n    public int sum(int a, int b) {\n        return a + b;\n    }\n}\n"),
    ]
    tp = sum(1 for lang, code in positives if SecurityAgent().analyze(code, lang)["issues"])
    fp = sum(1 for lang, code in negatives if SecurityAgent().analyze(code, lang)["issues"])
    recall = tp / len(positives)
    fp_rate = fp / len(negatives)
    assert recall == 1.0
    assert fp_rate == 0.0
