"""Run the pipeline over the labelled sample classes and compare with 8x8's human ratings.

Usage:
  python scripts/eval_samples.py --data "<path to 'class recordings' folder>" [--cache ../_cache] [--only B482,B558] [--transcript-only]

Recordings are read locally and are never copied into this repository.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv  # noqa: E402

from assessor import llm  # noqa: E402
from assessor.pipeline import run  # noqa: E402

LABEL_MAP = {"excellent": "Excellent", "good": "Good", "average": "Average", "weak": "Poor", "quality issue": "Poor", "demo": "?"}
ORDER = ["Poor", "Average", "Good", "Excellent"]


def samples(root: Path):
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for vid in sorted(folder.glob("*.mp4")):
            batch = vid.stem.split(" ")[0]
            if folder.name == "demo":
                vtts = [v for v in folder.glob("*.vtt") if vid.stem.split()[-1].lower() in v.stem.lower()]
            else:
                vtts = [v for v in folder.glob("*.vtt") if v.stem.split(" ")[0].lower() == batch.lower()]
            yield folder.name, batch if folder.name != "demo" else vid.stem.replace(" ", "_"), vid, (vtts[0] if vtts else None)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default=None, help="Folder with pre-transcoded <label>__<batch>.mp4 files")
    ap.add_argument("--only", default="")
    ap.add_argument("--transcript-only", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="eval_results")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    client = llm.get_client()
    only = {s.strip().lower() for s in args.only.split(",") if s.strip()}
    rows = []
    for label, batch, vid, vtt in samples(Path(args.data)):
        if only and batch.lower() not in only and label not in only:
            continue
        cached = None
        if args.cache and label != "demo":
            c = Path(args.cache) / f"{label.replace(' ', '_')}__{batch}.mp4"
            cached = c if c.exists() else None
        print(f"\n=== {label} / {batch} ===", flush=True)
        try:
            rep = run(None if (args.transcript_only or cached) else vid,
                      vtt.read_text(encoding="utf-8", errors="ignore") if vtt else None,
                      client=client, model=args.model,
                      pre_transcoded=None if args.transcript_only else cached)
        except Exception as e:  # noqa: BLE001
            print("FAILED:", e)
            continue
        tag = f"{label.replace(' ', '_')}__{batch}{'__tx' if args.transcript_only else ''}"
        (out / f"{tag}.json").write_text(json.dumps(rep.to_dict(), indent=2, default=str), encoding="utf-8")
        truth = LABEL_MAP.get(label, "?")
        rows.append((label, batch, truth, rep.tier.raw_tier, rep.tier.tier, rep.tier.score, rep.tier.caps, rep.meta))

    print("\n\n| Class | Human | Rubric only | Final | Score | Caps | Tokens | Sec |")
    print("|---|---|---|---|---|---|---|---|")
    exact = adj = n = 0
    for label, batch, truth, raw, final, score, caps, meta in rows:
        print(f"| {label}/{batch} | {truth} | {raw} | {final} | {score} | {'; '.join(caps) or '-'} | {meta.get('prompt_tokens')} | {meta.get('seconds')} |")
        if truth in ORDER:
            n += 1
            exact += truth == final
            adj += abs(ORDER.index(truth) - ORDER.index(final)) <= 1
    if n:
        print(f"\nExact: {exact}/{n}   Within one tier: {adj}/{n}")


if __name__ == "__main__":
    main()
