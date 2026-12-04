"""End-to-end orchestration with ephemeral, privacy-preserving file handling."""
from __future__ import annotations

import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import guardrails, llm
from .media import MediaTelemetry, probe, telemetry, transcode
from .prompt import build_user_prompt
from .schema import ModelAssessment
from .scoring import TierResult, compute_tier, consensus
from .transcript import TranscriptSignals, compact_transcript, compute_signals, parse_vtt


@dataclass
class Report:
    tier: TierResult
    assessment: ModelAssessment
    transcript_signals: TranscriptSignals | None
    media: MediaTelemetry | None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "tier": self.tier.tier,
            "score": self.tier.score,
            "uncapped_tier": self.tier.raw_tier,
            "caps_applied": self.tier.caps,
            "pillar_scores": self.tier.pillar_scores,
            "criterion_scores": self.tier.criterion_scores,
            "samples": self.tier.n_samples,
            "score_spread": self.tier.score_spread,
            "assessment": self.assessment.model_dump(),
            "media_telemetry": self.media.__dict__ if self.media else None,
            "meta": self.meta,
        }


def run(video_path: Path | None, vtt_text: str | None, log: Callable[[str], None] = print,
        client=None, model: str | None = None, pre_transcoded: Path | None = None) -> Report:
    if video_path is None and pre_transcoded is None and not vtt_text:
        raise ValueError("Provide a recording and/or a transcript.")
    t0 = time.time()
    client = client or llm.get_client()
    workdir = Path(tempfile.mkdtemp(prefix="class_eval_"))
    try:
        sig = cues = None
        if vtt_text:
            cues = parse_vtt(vtt_text)
            sig = compute_signals(cues) if cues else None
            log(f"Transcript parsed: {len(cues)} lines" + (f", tutor = {sig.tutor}" if sig else ""))

        small, tel, duration = None, None, (sig.duration_s if sig else 0.0)
        if video_path is not None or pre_transcoded is not None:
            if pre_transcoded is not None:
                small = pre_transcoded
                duration = probe(small)["duration"]
            else:
                info = probe(video_path)
                if not info["has_video"] and not info["has_audio"]:
                    raise ValueError("The file has no audio or video streams.")
                duration = info["duration"]
                guardrails.check_duration(duration)
                log(f"Compressing {duration / 60:.0f}-min recording for analysis…")
                small = transcode(video_path, workdir / "small.mp4")
            tel = telemetry(small, duration)
            log(f"Media telemetry computed ({small.stat().st_size / 1e6:.1f} MB analysis copy)")

        prompt = build_user_prompt(
            transcript_signals=sig.to_prompt_block() if sig else None,
            media_telemetry=tel.to_prompt_block() if tel else None,
            transcript=compact_transcript(cues) if cues else None,
            has_video=small is not None,
        )
        kwargs = {"model": model} if model else {}
        if small is not None:
            log("Uploading analysis copy to Gemini…")
            with llm.uploaded(client, small, log) as f:
                log("Model is watching and listening to the class…")
                samples, meta = llm.assess_ensemble(client, prompt, f, duration, log=log, **kwargs)
        else:
            log("Transcript-only assessment…")
            samples, meta = llm.assess_ensemble(client, prompt, None, duration, log=log, **kwargs)

        assessment, mean_scores = consensus(samples)
        result = compute_tier(assessment, mean_scores, samples)
        meta["score_spread"] = result.score_spread
        meta.update({"seconds": round(time.time() - t0, 1), "mode": "video+transcript" if small and cues else ("video" if small else "transcript")})
        log(f"Done: {result.tier} ({result.score})")
        return Report(result, assessment, sig, tel, meta)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
