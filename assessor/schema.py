"""Structured output the multimodal model must return.

Field order matters: evidence is generated BEFORE the score so the model reasons from
observations instead of rationalising a number it already picked.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    timestamp: str = Field(description="MM:SS or H:MM:SS in the recording where this is observable.")
    observation: str = Field(description="Concrete, specific observation (who/what/how), not a generic statement.")


class Criterion(BaseModel):
    evidence: list[Evidence] = Field(description="2-5 timestamped observations supporting the score.")
    rationale: str = Field(description="One or two sentences linking the evidence to the score anchors.")
    score: int = Field(description="1-5 using the rubric anchors.")


class Flags(BaseModel):
    branded_background_present: bool = Field(description="Tutor uses the 8x8 branded virtual background for most of the class.")
    background_quality_issue: bool = Field(description="Virtual background visibly glitches/blurs the tutor or reduces clarity.")
    tutor_face_clearly_visible: bool = Field(description="Tutor's face is clearly visible (framed, lit, unobstructed) for most of the class.")
    tutor_camera_off_episodes: int = Field(description="Number of distinct periods where the tutor's camera is off/they leave frame while teaching.")
    lighting_adequate: bool
    rapport_before_content: bool = Field(description="Tutor greets/warms up the children before starting content or revision.")
    new_joiners_present: Literal["yes", "no", "unclear"]
    new_joiners_invited_to_introduce: bool
    homework_assigned: bool
    topic_media_used: bool = Field(description="Topic-related video, animation, slides, game or puzzle shown/played.")
    proper_conclusion: bool = Field(description="Class is wrapped up with a recap / goodbye rather than ending abruptly.")
    primary_language: str


class ModelAssessment(BaseModel):
    class_overview: str = Field(description="2-3 sentences: topic, number of children, overall flow.")
    flags: Flags
    background_setup: Criterion
    tutor_visibility: Criterion
    opening_rapport: Criterion
    new_joiner_welcome: Criterion
    individual_engagement: Criterion
    inclusivity: Criterion
    energy_warmth: Criterion
    teaching_aids: Criterion
    closure_homework: Criterion
    strengths: list[str] = Field(description="3-5 specific strengths with timestamps.")
    improvements: list[str] = Field(description="3-5 specific, actionable improvements with timestamps.")


CRITERIA: dict[str, dict] = {
    "background_setup": {
        "label": "8x8 background & setup", "pillar": "Presentation", "weight": 0.1,
        "anchors": "5 = branded 8x8 background throughout, clean edges, professional setup. 3 = background present but glitchy/blurring the tutor or inconsistent. 1 = no 8x8 background / cluttered or personal room.",
    },
    "tutor_visibility": {
        "label": "Face, camera & lighting", "pillar": "Presentation", "weight": 0.12,
        "anchors": "5 = face well lit, centred, camera on whole class. 3 = dim lighting or occasional camera-off. 1 = face not visible / camera off repeatedly / very dark.",
    },
    "opening_rapport": {
        "label": "Opening & rapport", "pillar": "Structure", "weight": 0.16,
        "anchors": "5 = warm greeting, chats with children by name, settles the class before content. 3 = brief hello then straight to content. 1 = jumps directly into revision/content with no rapport.",
    },
    "new_joiner_welcome": {
        "label": "Welcoming new joiners", "pillar": "Structure", "weight": 0.05,
        "anchors": "5 = new children are welcomed and given time to introduce themselves. 3 = acknowledged briefly. 1 = new children ignored. If no new joiners, score how the tutor handles introductions/attendance generally.",
    },
    "individual_engagement": {
        "label": "Individual questioning", "pillar": "Engagement", "weight": 0.12,
        "anchors": "5 = frequently calls children by name with individual questions and waits for answers. 3 = mostly open questions to the group, some names. 1 = lecture with almost no questions to individuals.",
    },
    "inclusivity": {
        "label": "Includes every child", "pillar": "Engagement", "weight": 0.1,
        "anchors": "5 = every child gets one-to-one attention, including during activities/puzzles; quiet children drawn in. 3 = a few children dominate. 1 = most children never addressed.",
    },
    "energy_warmth": {
        "label": "Energy & warmth of voice", "pillar": "Delivery", "weight": 0.2,
        "anchors": "5 = cheerful, energetic, encouraging tone suited to children; frequent praise. 3 = polite but flat/monotone or rushed. 1 = dull, impatient or cold.",
    },
    "teaching_aids": {
        "label": "Videos, visuals & activities", "pillar": "Delivery", "weight": 0.05,
        "anchors": "5 = topic-related videos/animations/slides/puzzles used well. 3 = some screen content. 1 = talk only.",
    },
    "closure_homework": {
        "label": "Conclusion & homework", "pillar": "Structure", "weight": 0.1,
        "anchors": "5 = recap of the lesson, homework clearly assigned, warm goodbye. 3 = goodbye but no recap or no homework. 1 = abrupt end.",
    },
}

assert abs(sum(c["weight"] for c in CRITERIA.values()) - 1.0) < 1e-9

TIERS = ("Poor", "Average", "Good", "Excellent")
