"""Spend guardrails for the hosted demo: daily run cap, max recording length, and a usage log.

The log holds only counts and token numbers (no names, file names or content).
State lives in the app container's temp dir; a restart resets the daily counter, which is acceptable for a demo.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import threading
from pathlib import Path

MAX_RUNS_PER_DAY = int(os.getenv("MAX_RUNS_PER_DAY", "20"))
MAX_DURATION_MIN = float(os.getenv("MAX_DURATION_MIN", "120"))
_STATE = Path(os.getenv("USAGE_DIR", tempfile.gettempdir())) / "class_eval_usage.jsonl"
_LOCK = threading.Lock()


class LimitExceeded(Exception):
    pass


def _today() -> str:
    return dt.datetime.now(dt.timezone.utc).date().isoformat()


def _entries() -> list[dict]:
    if not _STATE.exists():
        return []
    out = []
    for line in _STATE.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def runs_today() -> int:
    t = _today()
    return sum(1 for e in _entries() if e.get("date") == t)


def check_run_allowed() -> None:
    if runs_today() >= MAX_RUNS_PER_DAY:
        raise LimitExceeded(f"Daily assessment limit reached ({MAX_RUNS_PER_DAY}). Please try again tomorrow.")


def check_duration(duration_s: float) -> None:
    if duration_s > MAX_DURATION_MIN * 60:
        raise LimitExceeded(f"Recording is {duration_s / 60:.0f} min; the limit is {MAX_DURATION_MIN:.0f} min.")


def record(meta: dict, duration_s: float, tier: str) -> None:
    entry = {
        "date": _today(),
        "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "duration_min": round(duration_s / 60, 1),
        "tier": tier,
        **{k: meta.get(k) for k in ("model", "samples", "cached", "prompt_tokens", "cached_tokens", "output_tokens", "seconds")},
    }
    with _LOCK:
        with open(_STATE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    print("[usage]", json.dumps(entry), flush=True)  # visible in hosting logs
