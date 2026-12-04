"""Streamlit front-end: upload a class recording (+ optional transcript) and get a reasoned quality tier."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

from assessor import guardrails
from assessor.pipeline import run
from assessor.schema import CRITERIA

load_dotenv()
for k in ("GEMINI_API_KEY", "GEMINI_MODEL", "APP_PASSCODE"):
    try:
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = str(st.secrets[k])
    except Exception:  # noqa: BLE001 - no secrets file locally
        pass

st.set_page_config(page_title="Class Quality Assessor", page_icon="🎓", layout="wide")

TIER_COLORS = {"Excellent": "#1b7f4b", "Good": "#2f6fb3", "Average": "#b7791f", "Poor": "#b83232"}


def gate() -> None:
    code = os.getenv("APP_PASSCODE")
    if not code or st.session_state.get("authed"):
        return
    st.title("🎓 Class Quality Assessor")
    entered = st.text_input("Access code", type="password")
    if entered == code:
        st.session_state.authed = True
        st.rerun()
    elif entered:
        st.error("Incorrect access code.")
    st.stop()


def download(url: str, dest: Path) -> Path:
    if "drive.google.com" in url and "/file/d/" in url:
        fid = url.split("/file/d/")[1].split("/")[0]
        url = f"https://drive.google.com/uc?export=download&id={fid}&confirm=t"
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    return dest


def render(report) -> None:
    t, a = report.tier, report.assessment
    color = TIER_COLORS[t.tier]
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(
            f"<div style='border-radius:14px;padding:22px;background:{color};color:white;text-align:center'>"
            f"<div style='font-size:14px;opacity:.85'>CLASS QUALITY</div>"
            f"<div style='font-size:42px;font-weight:700'>{t.tier}</div>"
            f"<div style='font-size:16px'>Rubric score {t.score:.0f}/100</div></div>",
            unsafe_allow_html=True,
        )
        if t.n_samples > 1:
            agree = "high" if t.score_spread <= 6 else ("moderate" if t.score_spread <= 12 else "low")
            st.caption(f"Consensus of {t.n_samples} independent AI reviews · agreement: **{agree}** "
                       f"(score spread {t.score_spread:.0f} pts)")
            if agree == "low":
                st.info("The AI reviews disagreed noticeably on this class; a human spot-check is recommended.")
        if t.caps:
            st.warning("**Compliance rules applied**\n\n" + "\n".join(f"- {c}" for c in t.caps)
                       + f"\n\n_Rubric alone would give: {t.raw_tier}_")
    with c2:
        st.markdown("#### Overview")
        st.write(a.class_overview)
        for pillar, val in t.pillar_scores.items():
            st.progress(int(val), text=f"{pillar}: {val:.0f}/100")

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("#### ✅ Strengths")
        for s in a.strengths:
            st.markdown(f"- {s}")
    with s2:
        st.markdown("#### 🎯 What to improve")
        for s in a.improvements:
            st.markdown(f"- {s}")

    st.markdown("#### Criterion-by-criterion evidence")
    for key, spec in CRITERIA.items():
        c = getattr(a, key)
        na = key == "new_joiner_welcome" and a.flags.new_joiners_present == "no"
        badge = "n/a" if na else f"{t.criterion_scores.get(key, c.score):.1f}/5"
        with st.expander(f"{spec['label']} — {badge}"):
            st.caption(c.rationale)
            for e in c.evidence:
                st.markdown(f"`{e.timestamp}` {e.observation}")

    f = a.flags
    st.markdown("#### Checklist")
    checks = {
        "8x8 branded background": f.branded_background_present,
        "Background clean (no clarity issue)": not f.background_quality_issue,
        "Tutor face clearly visible": f.tutor_face_clearly_visible,
        "Camera stayed on": f.tutor_camera_off_episodes == 0,
        "Adequate lighting": f.lighting_adequate,
        "Rapport before content": f.rapport_before_content,
        "New joiners introduced": f.new_joiners_invited_to_introduce if f.new_joiners_present == "yes" else None,
        "Topic media / activities": f.topic_media_used,
        "Proper conclusion": f.proper_conclusion,
        "Homework assigned": f.homework_assigned,
    }
    cols = st.columns(2)
    for i, (label, ok) in enumerate(checks.items()):
        icon = "➖" if ok is None else ("✅" if ok else "❌")
        cols[i % 2].markdown(f"{icon} {label}")

    with st.expander("Objective signals (computed without AI)"):
        sig, tel = report.transcript_signals, report.media
        if tel:
            st.text(tel.to_prompt_block())
        if sig:
            st.text(sig.to_prompt_block())
        st.json(report.meta)

    st.download_button("Download full assessment (JSON)", json.dumps(report.to_dict(), indent=2, default=str),
                       file_name="class_assessment.json", mime="application/json")


def main() -> None:
    gate()
    st.title("🎓 Class Quality Assessor")
    st.caption("Upload an 8x8 class recording. The AI watches the video, listens to the audio and reads the transcript, "
               "then rates the class as Poor / Average / Good / Excellent with timestamped evidence.")

    with st.sidebar:
        st.markdown("### How it works")
        st.markdown(
            "1. FFmpeg compresses the recording to 360p @ 1 fps + mono audio and measures lighting, frozen video and audio activity.\n"
            "2. The Zoom transcript (optional) is parsed for objective signals: who spoke, names called, homework mentions, shared videos.\n"
            "3. Gemini watches + listens to the class 3 times in parallel (self-consistency) and scores 9 rubric criteria "
            "with timestamped evidence; scores are averaged and flags majority-voted.\n"
            "4. Python computes the tier from the scores and applies 8x8 compliance rules (background, face visibility, camera).")
        st.caption(f"Assessments today: {guardrails.runs_today()}/{guardrails.MAX_RUNS_PER_DAY} · "
                   f"max length {guardrails.MAX_DURATION_MIN:.0f} min")
        st.markdown("### Privacy")
        st.markdown("Files are processed in a temporary folder and deleted after the run. The copy sent to Gemini is deleted "
                    "immediately after analysis. Nothing is stored.")

    src = st.radio("Recording source", ["Upload file", "Link (direct / Google Drive)"], horizontal=True)
    video_file = url = None
    if src == "Upload file":
        video_file = st.file_uploader("Class recording", type=["mp4", "mov", "mkv", "webm", "m4a", "mp3"])
    else:
        url = st.text_input("Recording URL")
    vtt_file = st.file_uploader("Zoom transcript (.vtt) — optional but improves accuracy", type=["vtt", "txt"])

    if not st.button("Assess class", type="primary", disabled=not (video_file or url or vtt_file)):
        if "report" in st.session_state:
            render(st.session_state.report)
        return

    try:
        guardrails.check_run_allowed()
    except guardrails.LimitExceeded as e:
        st.error(str(e))
        return

    tmp = Path(tempfile.mkdtemp(prefix="upload_"))
    try:
        video_path = None
        with st.status("Assessing class…", expanded=True) as status:
            if video_file:
                video_path = tmp / ("input" + Path(video_file.name).suffix)
                with open(video_path, "wb") as fh:
                    shutil.copyfileobj(video_file, fh, 1 << 20)
            elif url:
                st.write("Downloading recording…")
                video_path = download(url, tmp / "input.mp4")
            vtt_text = vtt_file.getvalue().decode("utf-8", errors="ignore") if vtt_file else None
            report = run(video_path, vtt_text, log=st.write)
            guardrails.record(report.meta, report.media.duration_s if report.media else
                              (report.transcript_signals.duration_s if report.transcript_signals else 0), report.tier.tier)
            status.update(label=f"Assessment complete: {report.tier.tier}", state="complete")
        st.session_state.report = report
        render(report)
    except guardrails.LimitExceeded as e:
        st.error(str(e))
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if "402" in msg or "RESOURCE_EXHAUSTED" in msg:
            st.error("The AI service quota for this demo is exhausted. Please contact the submitter.")
        else:
            st.error(f"Assessment failed: {msg[:300]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


main()
