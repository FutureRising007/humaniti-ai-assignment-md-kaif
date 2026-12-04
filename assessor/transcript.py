"""Zoom-style WebVTT parsing and objective, transcript-derived class signals.

These signals are deterministic (no LLM) and serve two purposes:
1. Ground the multimodal model with hard facts (who spoke, how often, when HW was mentioned).
2. Act as evidence in the final report, independent of the model.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

_TS = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[.,](\d{3})")
_SPEAKER = re.compile(r"^([^:]{1,60}):\s*(.*)$")


@dataclass
class Cue:
    start: float
    end: float
    speaker: str
    text: str


def fmt_ts(seconds: float) -> str:
    s = int(max(seconds, 0))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def parse_vtt(text: str) -> list[Cue]:
    cues: list[Cue] = []
    lines = text.replace("\r\n", "\n").split("\n")
    i = 0
    while i < len(lines):
        m = _TS.search(lines[i])
        if not m:
            i += 1
            continue
        g = list(map(int, m.groups()))
        start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        i += 1
        body = []
        while i < len(lines) and lines[i].strip():
            body.append(lines[i].strip())
            i += 1
        raw = " ".join(body)
        sm = _SPEAKER.match(raw)
        speaker, utter = (sm.group(1).strip(), sm.group(2).strip()) if sm else ("Unknown", raw)
        if utter:
            cues.append(Cue(start, end, speaker, utter))
    return cues


HW_PAT = re.compile(r"\b(home\s?work|hw|assignment|worksheet|practice (?:at|this at) home|task for (?:you|next class))\b", re.I)
GREET_PAT = re.compile(r"\b(good (?:morning|afternoon|evening)|hello|hi|how are you|welcome|namaste)\b", re.I)
INTRO_PAT = re.compile(r"\b(introduce (?:yourself|yourselves)|your name|tell (?:me|us) about yourself|new (?:student|joiner|friend)s?|joined (?:newly|today|for the first time)|first class)\b", re.I)
VIDEO_PAT = re.compile(r"\b(video|watch|screen ?share|share (?:my|the) screen|animation|game|quiz|puzzle|activity)\b", re.I)
PRAISE_PAT = re.compile(r"\b(very good|good job|excellent|great|awesome|well done|super|perfect|brilliant|nice|correct)\b", re.I)
CAMERA_PAT = re.compile(r"\b(can'?t see you|camera|not visible|video (?:is )?off|turn on (?:your|the) video|network|disconnected|can'?t hear|not clear|lagging)\b", re.I)


@dataclass
class TranscriptSignals:
    duration_s: float
    tutor: str
    students: list[str]
    tutor_talk_share: float
    student_turns: int
    students_who_spoke: int
    students_addressed_by_name: list[str]
    tutor_questions: int
    praise_count: int
    first_teaching_ts: float
    greeting_hits: list[tuple[float, str]] = field(default_factory=list)
    intro_hits: list[tuple[float, str]] = field(default_factory=list)
    homework_hits: list[tuple[float, str]] = field(default_factory=list)
    media_activity_hits: list[tuple[float, str]] = field(default_factory=list)
    av_issue_hits: list[tuple[float, str]] = field(default_factory=list)
    long_silences: list[tuple[float, float]] = field(default_factory=list)
    student_turns_by_name: dict[str, int] = field(default_factory=dict)
    shared_audio_seconds: float = 0.0
    shared_audio_spans: list[tuple[float, float]] = field(default_factory=list)

    def to_prompt_block(self) -> str:
        def hits(h, n=6):
            return "; ".join(f"[{fmt_ts(t)}] {s[:90]}" for t, s in h[:n]) or "none found"

        addressed = len(self.students_addressed_by_name)
        lines = [
            f"- Transcript span: {fmt_ts(self.duration_s)}; identified tutor: {self.tutor}",
            f"- Distinct student speakers: {len(self.students)}; students who spoke: {self.students_who_spoke}; total student turns: {self.student_turns}",
            f"- Students the tutor addressed BY NAME: {addressed}/{len(self.students)} ({', '.join(self.students_addressed_by_name[:12]) or 'none'})",
            f"- Tutor share of spoken words: {self.tutor_talk_share:.0%}; tutor questions asked: {self.tutor_questions}; praise phrases: {self.praise_count}",
            f"- Greeting / rapport phrases: {hits(self.greeting_hits)}",
            f"- Self-introduction / new-joiner cues: {hits(self.intro_hits)}",
            f"- Homework mentions: {hits(self.homework_hits)}",
            f"- Video / activity / screen-share cues: {hits(self.media_activity_hits)}",
            f"- Shared-audio playback (tutor playing a video/clip): {fmt_ts(self.shared_audio_seconds)} total"
            + (f" starting {', '.join(fmt_ts(a) for a, _ in self.shared_audio_spans[:6])}" if self.shared_audio_spans else ""),
            f"- Audio/video problem cues: {hits(self.av_issue_hits)}",
            f"- Silences > 90s in transcript: {', '.join(f'{fmt_ts(a)}–{fmt_ts(b)}' for a, b in self.long_silences[:8]) or 'none'}",
        ]
        return "\n".join(lines)


def _first_name(name: str) -> str:
    return re.split(r"[\s_.]+", name.strip())[0]


SHARED_AUDIO = re.compile(r"^audio shared by\s", re.I)


def _shared_spans(cues: list[Cue]) -> list[tuple[float, float]]:
    spans: list[list[float]] = []
    for c in cues:
        if spans and c.start - spans[-1][1] < 20:
            spans[-1][1] = c.end
        else:
            spans.append([c.start, c.end])
    return [(a, b) for a, b in spans]


def compute_signals(cues: list[Cue]) -> TranscriptSignals:
    if not cues:
        raise ValueError("Transcript contains no cues.")
    shared = [c for c in cues if SHARED_AUDIO.match(c.speaker)]
    all_cues = cues
    cues = [c for c in cues if not SHARED_AUDIO.match(c.speaker)] or all_cues
    words = Counter()
    turns = Counter()
    for c in cues:
        words[c.speaker] += len(c.text.split())
        turns[c.speaker] += 1
    tutor = words.most_common(1)[0][0]
    students = [s for s in turns if s != tutor and s != "Unknown"]
    tutor_cues = [c for c in cues if c.speaker == tutor]
    total_words = sum(words.values()) or 1

    # Name-calling: a student's first name (>=3 chars) appears in a tutor utterance.
    addressed = []
    tutor_text_lower = [(c.start, c.text.lower()) for c in tutor_cues]
    for s in students:
        fn = _first_name(s).lower()
        if len(fn) < 3:
            continue
        pat = re.compile(rf"\b{re.escape(fn)}\b")
        if any(pat.search(t) for _, t in tutor_text_lower):
            addressed.append(s)

    def find(pat, pool):
        return [(c.start, c.text) for c in pool if pat.search(c.text)]

    # First "teaching" moment: first tutor utterance of substance after the waiting chatter.
    first_teach = next((c.start for c in tutor_cues if len(c.text.split()) >= 12), tutor_cues[0].start)

    silences = []
    for a, b in zip(all_cues, all_cues[1:]):
        if b.start - a.end > 90:
            silences.append((a.end, b.start))

    return TranscriptSignals(
        duration_s=all_cues[-1].end - all_cues[0].start,
        tutor=tutor,
        students=students,
        tutor_talk_share=words[tutor] / total_words,
        student_turns=sum(turns[s] for s in students),
        students_who_spoke=sum(1 for s in students if turns[s] >= 2),
        students_addressed_by_name=addressed,
        tutor_questions=sum(c.text.count("?") for c in tutor_cues),
        praise_count=len(find(PRAISE_PAT, tutor_cues)),
        first_teaching_ts=first_teach,
        greeting_hits=find(GREET_PAT, tutor_cues),
        intro_hits=find(INTRO_PAT, tutor_cues),
        homework_hits=find(HW_PAT, tutor_cues),
        media_activity_hits=find(VIDEO_PAT, tutor_cues),
        av_issue_hits=find(CAMERA_PAT, cues),
        long_silences=silences,
        student_turns_by_name={s: turns[s] for s in students},
        shared_audio_seconds=sum(c.end - c.start for c in shared),
        shared_audio_spans=_shared_spans(shared),
    )


def compact_transcript(cues: list[Cue], max_chars: int = 120_000) -> str:
    """Timestamped transcript for the prompt; evenly thinned if very long."""
    lines = [f"[{fmt_ts(c.start)}] {c.speaker}: {c.text}" for c in cues]
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    step = len(text) / max_chars
    keep = lines[:: max(2, round(step))]
    return "\n".join(keep) + "\n[transcript thinned for length]"
