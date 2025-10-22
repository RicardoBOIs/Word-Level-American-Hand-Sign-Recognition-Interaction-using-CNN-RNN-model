"""
gemini_client.py – minimal, robust wrapper around Google Generative‑Language REST API
────────────────────────────────────────────────────────────────────────────────────
* 404‑proof: maps the common aliases (“gemini‑pro”, “gemini‑flash” …) to the
  official v1beta model IDs so you never hit the wrong endpoint again.
* Simple  .generate()  and  .generate_stream()  helpers.
*  .glosses_to_sentence()  – utility used by the GUI to turn a list of ASL
  glosses into one English sentence.
"""
from __future__ import annotations
import os, json, requests
from typing import Iterable, List, Optional

# ── constants ────────────────────────────────────────────────────────────
_API_ROOT = "https://generativelanguage.googleapis.com/v1beta"

_MODEL_ALIAS: dict[str, str] = {
    "gemini-pro":                 "gemini-pro",
    "gemini-1.0-pro":             "gemini-pro",
    "gemini-1.5-pro-latest":      "gemini-1.5-pro-latest",
    "gemini-1.5-flash-latest":    "gemini-1.5-flash-latest",
    "gemini-flash":               "gemini-1.5-flash-latest",
    "gemini-2.0-flash":           "gemini-1.5-flash-latest",  # old alias
}


def _resolve_model(name: str) -> str:
    if name in _MODEL_ALIAS:
        return _MODEL_ALIAS[name]
    # already looks OK (contains dash and no colon)
    if "-" in name and ":" not in name:
        return name
    raise ValueError(f"[GeminiClient] Unknown model name '{name}'")


def _first_candidate_text(obj: dict) -> str:
    """GenerateContentResponse → str (may be empty)."""
    try:
        parts = obj["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    except Exception:
        return ""


class GeminiClient:
    """Very small convenience wrapper – no async, no  genai  dependency."""
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-pro",
        timeout: float = 6.0,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set (provide env var or constructor arg)."
            )
        self.model = _resolve_model(model)
        self.base = f"{_API_ROOT}/models/{self.model}"
        self.timeout = timeout
        self.sess = requests.Session()
        self.headers = {"Content-Type": "application/json"}

    # ── low‑level helpers ───────────────────────────────────────────────
    def _post(self, url: str, payload: dict, *, stream=False):
        r = self.sess.post(
            url,
            headers=self.headers
            if not stream
            else {"Accept": "text/event-stream", **self.headers},
            data=json.dumps(payload),
            timeout=self.timeout,
            stream=stream,
        )
        r.raise_for_status()
        return r

    # ── public API ──────────────────────────────────────────────────────
    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.4,
        max_tokens: int = 64,
        stop: Optional[List[str]] = None,
    ) -> str:
        url = f"{self.base}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "topP": 0.9,
                "stopSequences": stop or [],
            },
        }
        return _first_candidate_text(self._post(url, payload).json())

    def generate_stream(
        self,
        prompt: str,
        *,
        temperature: float = 0.4,
        max_tokens: int = 64,
    ) -> Iterable[str]:
        url = f"{self.base}:streamGenerateContent?alt=sse&key={self.api_key}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "topP": 0.9,
            },
        }
        with self._post(url, payload, stream=True) as r:
            for line in r.iter_lines(decode_unicode=True):
                if line.startswith("data:"):
                    try:
                        yield _first_candidate_text(json.loads(line[5:].strip()))
                    except Exception:
                        continue

    # ── convenience used by SignBridge ─────────────────────────────────
    def glosses_to_sentence(self, glosses: List[str]) -> str:
        if not glosses:
            return ""
        prompt = (
            "You receive a sequence of ASL glosses (space‑separated). "
            "Write one grammatical English sentence that best matches them. "
            "Keep it concise and natural.\n\n"
            f"Glosses: {' '.join(glosses)}\n\nSentence:"
        )
        return self.generate(prompt, temperature=0.3, max_tokens=60)
