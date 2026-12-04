# Results on the provided labelled samples

Model `gemini-3.8-flash`, 3-sample self-consistency, video + audio + transcript.
"Weak" and "Known quality issues" are both mapped to **Poor**.

| Class | Human | AI | Score | Spread* | Rule applied |
|---|---|---|---|---|---|
| excellent B472 | Excellent | **Excellent** ✓ | 93 | 10 | – |
| excellent B491 | Excellent | **Excellent** ✓ | 89 | 2 | – |
| good B435 | Good | **Good** ✓ | 70 | 7 | – |
| good B552 | Good | Average | 71 | 10 | Started content without rapport → max Average |
| average B516 | Average | **Average** ✓ | 68 | 0 | Background clarity issue → max Average |
| average B435 | Average | Poor | 50 | 8 | – |
| quality issue B392 | Poor | **Poor** ✓ | 55 | 7 | No 8x8 background → Poor |
| quality issue B441 | Poor | **Poor** ✓ | 35 | 12 | – |
| weak B482 | Poor | Average | 53 | 16 ⚠ | – |
| weak B558 | Poor | Good | 71 | 18 ⚠ | – |

**Exact: 6/10 · within one tier: 9/10.**
\* Spread = max − min score across the 3 reviews. ⚠ = shown to the user as *low agreement, human spot-check recommended*.
The two largest misses are exactly the two runs the system itself flags as uncertain.

## What changed between iterations

| Run | Change | Exact |
|---|---|---|
| v1 | Baseline: single review, first rubric | 6/10 |
| v2 | Prompt teaches Zoom *active-speaker* layout (model had read "child on screen" as "tutor camera off": Excellent B491 rated Poor); weights moved to criteria that actually vary | 5/10 (B491 fixed; run-to-run noise elsewhere) |
| v3 | 3-review self-consistency; homework no longer caps the tier (8x8 rated a no-homework class Excellent) | 6/10, 9/10 within one tier, both Excellent correct |

## Findings

* **Transcript-only signals cannot rank these classes.** The two "quality issue" classes had the *most* children called by name
  (9/9 and 5/5); they fail on what is only visible: no 8x8 background, face not visible.
* **`Audio shared by <tutor>`** in Zoom transcripts marks the tutor playing a video – a free signal for "plays topic videos".
* **Zoom auto-transcripts are noisy** (names and Malayalam garbled), so tone/energy is judged from the audio itself.
* **Labels are small and partly overlapping**: Average B435 consistently scores below both Weak classes. Thresholds were *not*
  tuned to force these 10 cases, to avoid overfitting two examples per tier.

## Cost

~200k input tokens per review of an hour-long class (≈ ½ video frames at 0.5 fps low-res, ½ audio). Three reviews ≈ Rs.40-45
per hour of class at observed rates. Explicit context caching was implemented (REST, since the SDK's cache endpoints failed) but
is off by default: cache creation took ~4 min and returned 503 for 2 of 3 classes.
