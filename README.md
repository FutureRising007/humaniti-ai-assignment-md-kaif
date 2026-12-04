---
title: Class Quality Assessor
emoji: 🎓
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# 8x8 Class Quality Assessor

Upload a recorded 8x8 online class (plus its Zoom `.vtt` transcript, optional) and get a **Poor / Average / Good / Excellent**
rating with timestamped, criterion-by-criterion evidence and concrete improvement suggestions.

## How it works

```
recording ──► FFmpeg: 360p @1fps + mono 16 kHz (~15 MB/hour) ──► objective telemetry (brightness, frozen video, audio activity)
transcript ─► VTT parser ──► objective signals (tutor, children who spoke, names called, homework, shared-video playback)
                    │
                    ▼
      Gemini (video + audio + transcript, uploaded once)
      3 independent reviews in parallel  ──►  9 rubric criteria (evidence first, then 1-5 score) + compliance flags
                    │
                    ▼
      Python scoring: mean criterion scores, majority-vote flags, weighted score, 8x8 compliance caps ──► tier
```

* **Rubric** – derived from 8x8's own reviewer feedback: branded background, face/camera/lighting, rapport before content,
  welcoming new joiners, calling children individually, including everyone, energy & warmth of voice, topic videos,
  conclusion & homework.
* **The model observes, Python decides.** The LLM never outputs the tier; it scores atomic criteria with timestamped evidence.
  Tier = weighted score + deterministic caps (no 8x8 background or face not visible → Poor; camera repeatedly off,
  no rapport, background/lighting issues → max Average).
* **Self-consistency.** Single Gemini runs varied by up to 17 points on the same class, so 3 reviews run in parallel on the
  same uploaded file; their spread is shown as an agreement indicator and low agreement asks for a human spot-check.
* **Privacy.** Files live in a temp folder for the duration of a run; the Gemini file and cache are deleted right after.
  Nothing is stored. Recordings are never committed to this repository.

## Run locally

Requirements: Python 3.11+, FFmpeg on PATH, a Gemini API key (paid tier).

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
cp .env.example .env          # then set GEMINI_API_KEY
streamlit run app.py
```

Evaluate against labelled recordings (folders named `excellent/ good/ average/ weak/ quality issue/`):

```bash
python scripts/eval_samples.py --data "/path/to/class recordings"
```

## Configuration (environment variables / Space secrets)

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | – | required |
| `GEMINI_MODEL` | `gemini-3.8-flash` | model |
| `ASSESS_SAMPLES` | `3` | self-consistency reviews per class |
| `APP_PASSCODE` | – | access code for the hosted app |
| `MAX_RUNS_PER_DAY` | `20` | spend guardrail |
| `MAX_DURATION_MIN` | `120` | reject longer recordings |
| `ENABLE_CONTEXT_CACHE` | `0` | experimental: cache video once for the 3 reviews (slower; 503s observed) |

## Results on the provided samples

See `RESULTS.md`.

## Project layout

```
app.py                  Streamlit UI
assessor/transcript.py  VTT parsing + objective transcript signals
assessor/media.py       FFmpeg compression + telemetry
assessor/schema.py      Structured-output schema and rubric anchors/weights
assessor/prompt.py      System prompt (incl. how to read Zoom active-speaker recordings)
assessor/llm.py         Gemini upload, context cache, parallel self-consistency, cleanup
assessor/scoring.py     Consensus, weighted score, compliance caps, tier
assessor/guardrails.py  Daily run cap, duration limit, usage log (token counts only)
scripts/eval_samples.py Batch evaluation against labelled samples
```
