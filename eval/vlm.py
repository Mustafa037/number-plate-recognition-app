"""VLM baseline: ask Gemini to read the plate from the whole photo.

Answers are cached on disk by (model, prompt, image hash), so a rerun costs no
API calls and the results table can be rebuilt offline. Requests are spaced to
stay under the free tier's per-minute limit.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.1-flash-lite"
PROMPT = (
    "Read the vehicle license plate in this photo. Return JSON with one key, \"plate\": the plate characters "
    "from left to right (top row first for two-row plates), without spaces or dashes. "
    "If there is more than one plate, return the most prominent one. If no plate is readable, return an empty string."
)
SCHEMA = {"type": "object", "properties": {"plate": {"type": "string"}}, "required": ["plate"]}


@dataclass
class VLMAnswer:
    plate: str
    ms: float
    input_tokens: int
    output_tokens: int
    cached: bool = False


class GeminiReader:
    def __init__(self, model: str = DEFAULT_MODEL, cache_dir: Path = Path("eval/cache"),
                 rpm: int = 14, offline: bool = False, api_key: str | None = None):
        self.model, self.cache_dir, self.offline = model, cache_dir, offline
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.interval = 60.0 / rpm
        self._next = 0.0
        if not offline and not self.api_key:
            raise SystemExit("GEMINI_API_KEY is not set (free key: https://aistudio.google.com/apikey), or use --offline")

    def key(self, image: bytes) -> str:
        h = hashlib.sha256()
        for part in (self.model.encode(), PROMPT.encode(), image):
            h.update(part)
        return h.hexdigest()[:32]

    def read(self, image: bytes, mime: str = "image/jpeg") -> VLMAnswer:
        path = self.cache_dir / f"{self.key(image)}.json"
        if path.is_file():
            d = json.loads(path.read_text(encoding="utf-8"))
            return VLMAnswer(d["plate"], d["ms"], d["input_tokens"], d["output_tokens"], cached=True)
        if self.offline:
            raise KeyError(f"no cached answer for this image ({path.name}) and --offline is set")
        answer = self._call(image, mime)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(answer.__dict__ | {"model": self.model}, ensure_ascii=False), encoding="utf-8")
        return answer

    def _call(self, image: bytes, mime: str) -> VLMAnswer:
        body = json.dumps({
            "contents": [{"role": "user", "parts": [
                {"inline_data": {"mime_type": mime, "data": base64.b64encode(image).decode()}},
                {"text": PROMPT}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": SCHEMA},
        }).encode()
        req = urllib.request.Request(f"{BASE}/models/{self.model}:generateContent", data=body, method="POST",
                                     headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})
        for attempt in range(5):
            wait = self._next - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._next = time.monotonic() + self.interval
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read())
                ms = (time.perf_counter() - t0) * 1000
                return parse(data, ms)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 503) or attempt == 4:
                    raise RuntimeError(f"Gemini HTTP {e.code}: {e.read()[:300]!r}") from e
                time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError("unreachable")


def parse(data: dict, ms: float) -> VLMAnswer:
    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    try:
        plate = str(json.loads(text).get("plate", ""))
    except (ValueError, AttributeError):
        plate = ""
    u = data.get("usageMetadata", {})
    out = int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0))
    return VLMAnswer(plate, ms, int(u.get("promptTokenCount", 0)), out)
