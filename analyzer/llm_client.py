"""
CODE QUAL v4.0 — Local LLM Client (Ollama) with Hybrid Fallback
Supports local Ollama (/api/chat, /api/embeddings) to avoid paid API dependencies.
Gracefully falls back to deterministic contextual reasoning when Ollama is offline.
"""

import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional
import httpx

logger = logging.getLogger("codequal.llm")

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


class OllamaClient:
    """Lightweight client for local Ollama inference with automatic health caching."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout: float = 180.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._lock = threading.Lock()

    def check_health(self) -> Dict[str, Any]:
        """Return availability status and installed models from local Ollama."""
        try:
            with httpx.Client(timeout=2.5) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                if resp.status_code == 200:
                    data = resp.json()
                    models = [m.get("name", "") for m in data.get("models", [])]
                    model_ready = any(
                        m == self.model or m.startswith(f"{self.model}:")
                        for m in models
                    )
                    return {
                        "available": True,
                        "provider": "ollama",
                        "base_url": self.base_url,
                        "configured_model": self.model,
                        "model_ready": model_ready,
                        "models": models,
                    }
        except Exception as exc:
            logger.warning("Ollama not reachable at %s: %s", self.base_url, exc)
        return {
            "available": False,
            "provider": "ollama-fallback",
            "base_url": self.base_url,
            "configured_model": self.model,
            "model_ready": False,
            "models": [],
        }

    def chat(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> Optional[str]:
        """Invoke local Ollama /api/chat. Returns None if Ollama is unreachable."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.1,
                "num_ctx": 2048,
                "num_predict": 320,
            },
        }
        if json_mode:
            payload["format"] = "json"

        try:
            with self._lock:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(f"{self.base_url}/api/chat", json=payload)
                    if resp.status_code == 200:
                        content = resp.json().get("message", {}).get("content", "").strip()
                        return content or None
                    logger.warning("Ollama chat returned HTTP %s: %s", resp.status_code, resp.text[:200])
        except Exception as exc:
            logger.warning("Ollama chat failed (using hybrid fallback): %s", exc)
        return None

    def chat_json(self, system_prompt: str, user_prompt: str) -> Optional[Dict[str, Any]]:
        """Invoke Ollama in JSON mode and parse the resulting JSON object."""
        raw = self.chat(system_prompt, user_prompt, json_mode=True)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Attempt to extract JSON block
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(raw[start : end + 1])
                except json.JSONDecodeError:
                    return None
        return None
