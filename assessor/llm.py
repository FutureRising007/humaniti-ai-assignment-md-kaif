"""Gemini multimodal calls.

Cost design: the video + prompt (~200k tokens/hour of class) is cached ONCE with explicit context caching,
then N self-consistency samples run in parallel against the cache, paying the discounted cached-token rate.
The cache and the uploaded file are always deleted afterwards. If caching fails, we fall back to plain calls.
"""
from __future__ import annotations

import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

import requests
from google import genai
from google.genai import types

from .prompt import SYSTEM_PROMPT
from .schema import ModelAssessment

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
DEFAULT_SAMPLES = int(os.getenv("ASSESS_SAMPLES", "3"))
LOW = types.PartMediaResolutionLevel.MEDIA_RESOLUTION_LOW
FINAL_INSTRUCTION = "Now return the assessment JSON for this class."


REST = "https://generativelanguage.googleapis.com/v1beta/"


def _api_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return key


def _headers() -> dict:
    return {"x-goog-api-key": _api_key(), "Content-Type": "application/json"}


def _inline_schema() -> dict:
    """Pydantic JSON schema with $refs inlined (field order preserved = evidence before score)."""
    raw = ModelAssessment.model_json_schema()
    defs = raw.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(raw)


_SCHEMA = _inline_schema()


def get_client(api_key: str | None = None) -> genai.Client:
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set.")
    return genai.Client(api_key=key)


@contextmanager
def uploaded(client: genai.Client, path: Path, log: Callable[[str], None] = print) -> Iterator[types.File]:
    f = client.files.upload(file=str(path), config={"mime_type": "video/mp4"})
    try:
        t0 = time.time()
        while f.state and f.state.name == "PROCESSING":
            if time.time() - t0 > 600:
                raise TimeoutError("Gemini file processing timed out.")
            time.sleep(4)
            f = client.files.get(name=f.name)
        if f.state and f.state.name == "FAILED":
            raise RuntimeError("Gemini could not process the video.")
        log("Video ready on Gemini File API")
        yield f
    finally:
        try:
            client.files.delete(name=f.name)
            log("Remote video copy deleted")
        except Exception:  # noqa: BLE001 - best effort; files also auto-expire after 48h
            pass


def _context_parts(user_prompt: str, video: types.File | None, duration_s: float) -> list[types.Part]:
    parts: list[types.Part] = []
    if video is not None:
        # Long classes: sample fewer frames so a 90-min class stays well inside the context window.
        fps = 1.0 if duration_s <= 1800 else 0.5
        parts.append(types.Part(
            file_data=types.FileData(file_uri=video.uri, mime_type="video/mp4"),
            video_metadata=types.VideoMetadata(fps=fps),
            media_resolution=types.PartMediaResolution(level=LOW),
        ))
    parts.append(types.Part(text=user_prompt))
    return parts


def _usage(resp, model: str) -> dict:
    u = resp.usage_metadata
    return {
        "model": model,
        "prompt_tokens": getattr(u, "prompt_token_count", None) or 0,
        "cached_tokens": getattr(u, "cached_content_token_count", None) or 0,
        "output_tokens": (getattr(u, "candidates_token_count", None) or 0) + (getattr(u, "thoughts_token_count", None) or 0),
    }


def _generate(client: genai.Client, model: str, contents, cfg: types.GenerateContentConfig) -> tuple[ModelAssessment, dict]:
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = client.models.generate_content(model=model, contents=contents, config=cfg)
            parsed = resp.parsed if isinstance(resp.parsed, ModelAssessment) else ModelAssessment.model_validate_json(resp.text)
            return parsed, _usage(resp, model)
        except Exception as e:  # noqa: BLE001
            last_err = e
            msg = str(e)
            if any(code in msg for code in ("402", "401", "403", "PERMISSION_DENIED", "INVALID_ARGUMENT")):
                break  # not transient: don't burn retries (or credits)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Gemini assessment failed: {last_err}")


def _rest_parts(user_prompt: str, video: types.File | None, duration_s: float) -> list[dict]:
    parts: list[dict] = []
    if video is not None:
        fps = 1.0 if duration_s <= 1800 else 0.5
        parts.append({"fileData": {"fileUri": video.uri, "mimeType": "video/mp4"}, "videoMetadata": {"fps": fps},
                      "mediaResolution": {"level": "MEDIA_RESOLUTION_LOW"}})
    parts.append({"text": user_prompt})
    return parts


def _create_cache(model: str, user_prompt: str, video: types.File | None, duration_s: float) -> str:
    # The google-genai SDK's cache endpoints are broken in this version, so the cache is managed over REST.
    body = {"model": f"models/{model}", "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": _rest_parts(user_prompt, video, duration_s)}], "ttl": "900s",
            "displayName": "class-eval"}
    last = ""
    for attempt in range(3):
        r = requests.post(REST + "cachedContents", headers=_headers(), json=body, timeout=600)
        if r.ok:
            return r.json()["name"]
        last = f"{r.status_code} {r.text[:200]}"
        if r.status_code < 500:
            break
        time.sleep(10 * (attempt + 1))  # 5xx on long videos is usually transient
    raise RuntimeError(last)


def _delete_cache(name: str) -> None:
    try:
        requests.delete(REST + name, headers=_headers(), timeout=30)
    except Exception:  # noqa: BLE001 - TTL expiry is the backstop
        pass


def _generate_cached(model: str, cache_name: str, seed: int) -> tuple[ModelAssessment, dict]:
    body = {"cachedContent": cache_name,
            "contents": [{"role": "user", "parts": [{"text": FINAL_INSTRUCTION}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": _SCHEMA,
                                 "temperature": 0.4, "seed": seed}}
    last = ""
    for attempt in range(3):
        r = requests.post(f"{REST}models/{model}:generateContent", headers=_headers(), json=body, timeout=600)
        if r.ok:
            j = r.json()
            text = "".join(p.get("text", "") for p in j["candidates"][0]["content"]["parts"] if not p.get("thought"))
            u = j.get("usageMetadata", {})
            return ModelAssessment.model_validate_json(text), {
                "model": model,
                "prompt_tokens": u.get("promptTokenCount", 0),
                "cached_tokens": u.get("cachedContentTokenCount", 0),
                "output_tokens": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
            }
        last = f"{r.status_code} {r.text[:300]}"
        if r.status_code in (400, 401, 402, 403, 404):
            break
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Gemini assessment failed: {last}")


def _sample_cfg(seed: int, cache_name: str | None) -> types.GenerateContentConfig:
    kw = dict(response_mime_type="application/json", response_schema=ModelAssessment, temperature=0.4, seed=seed)
    if cache_name:
        return types.GenerateContentConfig(cached_content=cache_name, **kw)
    return types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, **kw)


def assess_ensemble(client: genai.Client, user_prompt: str, video: types.File | None, duration_s: float,
                    model: str = DEFAULT_MODEL, n: int = DEFAULT_SAMPLES,
                    log: Callable[[str], None] = print) -> tuple[list[ModelAssessment], dict]:
    """Self-consistency: n independent assessments over one cached context, run in parallel."""
    cache = None
    # Off by default: on gemini-3.8-flash cache creation took ~4 min per class and returned 503 for 2 of 3 classes.
    if n > 1 and os.getenv("ENABLE_CONTEXT_CACHE", "0") == "1":
        try:
            cache = _create_cache(model, user_prompt, video, duration_s)
            log("Class context cached for the review panel")
        except Exception as e:  # noqa: BLE001
            log(f"Context caching unavailable ({str(e)[:80]}); running without cache")
    try:
        seeds = [7 + i * 101 for i in range(n)]
        if cache:
            jobs = [lambda s=s: _generate_cached(model, cache, s) for s in seeds]
        else:
            contents = [types.Content(role="user", parts=_context_parts(user_prompt, video, duration_s)
                                      + [types.Part(text=FINAL_INSTRUCTION)])]
            jobs = [lambda s=s: _generate(client, model, contents, _sample_cfg(s, None)) for s in seeds]
        results, errors = [], []
        with ThreadPoolExecutor(max_workers=n) as pool:
            for fut in [pool.submit(j) for j in jobs]:
                try:
                    results.append(fut.result())
                except Exception as e:  # noqa: BLE001
                    errors.append(str(e))
        if not results:
            raise RuntimeError(errors[0] if errors else "No assessment returned.")
        meta = {
            "model": model,
            "samples": len(results),
            "cached": bool(cache),
            "prompt_tokens": sum(m["prompt_tokens"] for _, m in results),
            "cached_tokens": sum(m["cached_tokens"] for _, m in results),
            "output_tokens": sum(m["output_tokens"] for _, m in results),
        }
        if errors:
            meta["failed_samples"] = len(errors)
        return [a for a, _ in results], meta
    finally:
        if cache:
            _delete_cache(cache)
