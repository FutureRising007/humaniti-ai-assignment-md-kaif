"""Deterministic tier calculation: the LLM observes and scores atomic criteria, Python decides the tier.

The caps encode non-negotiables visible in the reference feedback:
- "Known quality issues" classes (no background, face not visible) were rated lowest despite good interaction.
- Weak classes skipped rapport / had the camera off.
- Missing homework was the main note on otherwise Good classes.
"""
from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass, field

from .schema import CRITERIA, TIERS, Flags, ModelAssessment

THRESHOLDS = {"Excellent": 80.0, "Good": 65.0, "Average": 50.0}


@dataclass
class TierResult:
    score: float
    raw_tier: str
    tier: str
    pillar_scores: dict[str, float]
    criterion_scores: dict[str, float]
    caps: list[str] = field(default_factory=list)
    n_samples: int = 1
    score_spread: float = 0.0  # max-min of the per-sample totals (agreement indicator)


def _tier_for(score: float) -> str:
    for t in ("Excellent", "Good", "Average"):
        if score >= THRESHOLDS[t]:
            return t
    return "Poor"


def _cap(current: str, ceiling: str) -> str:
    return TIERS[min(TIERS.index(current), TIERS.index(ceiling))]


def consensus(samples: list[ModelAssessment]) -> tuple[ModelAssessment, dict[str, float]]:
    """Self-consistency: mean criterion scores, majority-vote flags, and the sample closest
    to the consensus is kept as the narrative (evidence, strengths, improvements)."""
    if len(samples) == 1:
        a = samples[0]
        return a, {k: float(getattr(a, k).score) for k in CRITERIA}
    mean = {k: statistics.fmean(max(1, min(5, getattr(a, k).score)) for a in samples) for k in CRITERIA}
    flags = {}
    for name in Flags.model_fields:
        vals = [getattr(a.flags, name) for a in samples]
        if name == "tutor_camera_off_episodes":
            flags[name] = int(statistics.median(vals))
        else:
            flags[name] = Counter(vals).most_common(1)[0][0]
    rep = min(samples, key=lambda a: sum(abs(getattr(a, k).score - mean[k]) for k in CRITERIA))
    merged = rep.model_copy(update={"flags": Flags(**flags)})
    return merged, mean


def _weighted(scores: dict[str, float], new_joiners_present: str) -> tuple[float, dict[str, float], dict[str, float]]:
    weights = {k: v["weight"] for k, v in CRITERIA.items()}
    scores = dict(scores)
    if new_joiners_present == "no":
        w = weights.pop("new_joiner_welcome")
        scores.pop("new_joiner_welcome")
        total = sum(weights.values())
        weights = {k: v / total * (total + w) for k, v in weights.items()}
    norm = {k: (scores[k] - 1) / 4 * 100 for k in scores}
    return sum(weights[k] * norm[k] for k in weights), weights, norm


def compute_tier(a: ModelAssessment, scores: dict[str, float] | None = None,
                 samples: list[ModelAssessment] | None = None) -> TierResult:
    f = a.flags
    weights = {k: v["weight"] for k, v in CRITERIA.items()}
    scores = dict(scores) if scores else {k: float(max(1, min(5, getattr(a, k).score))) for k in CRITERIA}

    # No new joiners -> that criterion is not applicable; redistribute its weight.
    if f.new_joiners_present == "no":
        w = weights.pop("new_joiner_welcome")
        scores.pop("new_joiner_welcome")
        total = sum(weights.values())
        weights = {k: v / total * (total + w) for k, v in weights.items()}

    norm = {k: (scores[k] - 1) / 4 * 100 for k in scores}
    total = sum(weights[k] * norm[k] for k in weights)

    pillars: dict[str, list[tuple[float, float]]] = {}
    for k in weights:
        pillars.setdefault(CRITERIA[k]["pillar"], []).append((weights[k], norm[k]))
    pillar_scores = {p: sum(w * s for w, s in v) / sum(w for w, _ in v) for p, v in pillars.items()}

    raw = _tier_for(total)
    tier, caps = raw, []

    def apply(ceiling: str, reason: str):
        nonlocal tier
        new = _cap(tier, ceiling)
        if new != tier:
            caps.append(f"{reason} -> capped at {ceiling}")
        tier = new

    if not f.branded_background_present:
        apply("Poor", "No 8x8 branded background (compliance requirement)")
    if not f.tutor_face_clearly_visible:
        apply("Poor", "Tutor's face not clearly visible")
    if f.tutor_camera_off_episodes >= 2:
        apply("Average", f"Tutor camera off {f.tutor_camera_off_episodes} times while teaching")
    if not f.rapport_before_content and scores["opening_rapport"] <= 2:
        apply("Average", "Started content without rapport building")
    if f.new_joiners_present == "yes" and not f.new_joiners_invited_to_introduce:
        apply("Good", "New joiners not given time to introduce themselves")
    # Missing homework is scored via closure_homework but NOT capped: 8x8 rated a class Excellent
    # while still suggesting the tutor "share HWs".
    if f.background_quality_issue or not f.lighting_adequate:
        apply("Average", "Background clarity or lighting issue")

    return TierResult(
        score=round(total, 1), raw_tier=raw, tier=tier,
        pillar_scores={k: round(v, 1) for k, v in pillar_scores.items()},
        criterion_scores={k: round(v, 2) for k, v in scores.items()}, caps=caps,
        n_samples=len(samples) if samples else 1,
        score_spread=round(max(t) - min(t), 1) if samples and len(samples) > 1 and (t := [
            _weighted({k: float(getattr(x, k).score) for k in CRITERIA}, f.new_joiners_present)[0] for x in samples]) else 0.0,
    )
