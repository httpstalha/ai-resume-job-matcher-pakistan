"""Streamlit UI: paste a resume and a job description, get the match.

Run:  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from resume_job_matcher.matcher import match  # noqa: E402

SAMPLE_RESUME = (
    "Ali from Lahore. BS in Computer Science. 2 years of experience "
    "building machine learning models with Python, pandas, scikit-learn "
    "and SQL. Skills: python, machine learning, pandas, numpy, sql, git, "
    "fastapi. I am a quick learner and a team player."
)
SAMPLE_JOB = (
    "Machine Learning Engineer required in Lahore. Build and evaluate "
    "machine learning models and deploy prediction services. Required "
    "skills: python, machine learning, scikit-learn, pandas, numpy, sql, "
    "git, statistics, docker. Minimum 2 years of experience. "
    "Education: BS in Computer Science."
)

st.set_page_config(page_title="AI Resume–Job Matcher — Pakistan", layout="wide")
st.title("🎯 AI Resume–Job Matcher — Pakistan")
st.caption(
    "Fully offline and explainable: TF-IDF from scratch + a curated "
    "skills dictionary. Supports human screening — it does not replace it."
)

left, right = st.columns(2)
with left:
    resume_text = st.text_area("Resume text", SAMPLE_RESUME, height=220)
with right:
    job_text = st.text_area("Job description", SAMPLE_JOB, height=220)

if st.button("Match", type="primary"):
    if len(resume_text.strip()) < 30 or len(job_text.strip()) < 30:
        st.error("Both texts need at least 30 characters of real content.")
    else:
        result = match(resume_text, job_text)
        st.metric("Match score", f"{result.score:.1f}/100", result.verdict)
        st.write(
            f"**TF-IDF cosine:** {result.tfidf_cosine:.3f} · "
            f"**Skill coverage:** "
            + (
                f"{result.skill_coverage:.0%}"
                if result.skill_coverage is not None
                else "n/a"
            )
        )
        st.write("**Matched skills:** " + (", ".join(result.matched_skills) or "—"))
        st.write("**Missing skills:** " + (", ".join(result.missing_skills) or "—"))
        st.write("**Top contributing terms:** " + (", ".join(result.top_terms) or "—"))
        for tip in result.tips_en:
            st.info(tip)
        for tip in result.tips_roman_urdu:
            st.success(tip)
