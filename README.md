# 🎯 AI Resume–Job Matcher — Pakistan

[![CI](https://github.com/httpstalha/ai-resume-job-matcher-pakistan/actions/workflows/ci.yml/badge.svg)](https://github.com/httpstalha/ai-resume-job-matcher-pakistan/actions/workflows/ci.yml)

An **offline, explainable resume ↔ job matching tool** for Pakistani job seekers and small companies. Paste a resume and a job description and get a 0–100 match score with the full breakdown: matched skills, missing skills, the terms driving the similarity, experience/education signals, and concrete improvement tips in **English and Roman Urdu**. It can also rank many jobs for one candidate, or many candidates for one job.

The matching core is **TF-IDF + cosine similarity implemented from scratch in pure Python** (no scikit-learn, no external APIs, no LLMs, no downloads) plus a curated skills dictionary for the Pakistani job market.

> ⚠️ **Honesty first:** the bundled dataset is **synthetic and template-generated**, and the evaluation numbers below measure ranking behaviour on that synthetic data only — they are **not real-world hiring accuracy**. This tool **supports human screening; it does not replace it**. A score is a starting point for a conversation, never a hiring decision on its own.

## Table of contents

- [The problem](#the-problem)
- [Features](#features)
- [How scoring works](#how-scoring-works)
- [Quickstart](#quickstart)
- [API](#api)
- [CLI](#cli)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Tech stack](#tech-stack)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Author](#author)

## The problem

Every internship or junior-role posting in Pakistan attracts the same pattern: fresh graduates and freelancers apply blindly to roles that don't fit their skills, and a small company (or a founder screening alone) drowns in hundreds of irrelevant CVs. Good candidates get missed because their resume uses different words than the job post ("ML" vs "machine learning", "JS" vs "JavaScript"), and applicants never learn *why* they were filtered out.

This project attacks both sides:

- **For job seekers:** score your resume against a job before applying, see exactly which required skills are missing, and get plain-language tips (English + Roman Urdu) on what to fix.
- **For small companies:** rank a pile of candidate resumes against one job description, with an explainable breakdown per candidate instead of a black-box number.

Everything runs **fully offline** on modest hardware — no API keys, no per-call cost, no candidate data leaving the machine.

## Features

| Feature | Detail |
|---|---|
| TF-IDF from scratch | Pure-Python tokenisation, English + Roman Urdu stopwords, unigram + bigram features, sublinear TF, smoothed IDF, L2-normalised sparse vectors |
| Skills dictionary | 83 canonical skills for the Pakistani market (Python, ML, Gen AI, React, Flutter, SQL, Excel, digital marketing, accounting, …) with aliases — `ml` → machine learning, `js` → javascript, `ms excel` → excel |
| Word-boundary safe | `ml` does not match inside `html`; `java` does not match inside `javascript`; `c++`, `c#`, `node.js` still detected |
| Explainable score | Matched / missing / extra skills, top contributing terms, verdict band (strong / good / partial / weak) |
| Bilingual tips | Concrete next steps in English **and Roman Urdu** |
| Experience & education signals | Extracts years of experience (including Roman Urdu *"2 saal ka tajurba"*) and degree level (intermediate → PhD) from both texts and compares them |
| Ranking both ways | Rank jobs for one resume, or candidates for one job; deterministic tie-breaking |
| Three interfaces | FastAPI REST API, Streamlit UI, and a CLI (`match`, `rank-jobs`, `skills`) |
| Reproducible | Seeded synthetic data generation (8 roles); held-out evaluation with a disjoint seed |
| Tested | 90 pytest tests; CI runs tests + offline evaluation on every push |

## How scoring works

```
score = 100 × (0.55 × tfidf_cosine + 0.45 × skill_coverage) / (0.55 + 0.45)
```

- **`tfidf_cosine`** — cosine similarity (0–1) between the TF-IDF vectors of the resume and the job text. Tokenisation lowercases, removes English and Roman Urdu stopwords, and uses unigrams + bigrams (so *"machine learning"* counts as a phrase, not just two words). Term frequency is sublinear (`1 + ln tf`) so repeating a keyword 20 times cannot game the score; IDF is smoothed (`ln((1+N)/(1+df)) + 1`).
- **`skill_coverage`** — share of the job's detected skills that also appear in the resume (`matched / required`). If a job text mentions no known skill, the score falls back to TF-IDF only and coverage is reported as `null`.
- **Weights** are configurable via `TFIDF_WEIGHT` / `SKILL_WEIGHT` (see `.env.example`).
- **Verdict bands:** `strong` ≥ 70, `good` ≥ 50, `partial` ≥ 30, otherwise `weak`.
- **Ranking** fits TF-IDF on the anchor text plus all items together (so words common to every job get low weight) and sorts by score, then skill coverage, then cosine, then id — fully deterministic.

Example: a 2-year ML candidate (Python, pandas, scikit-learn, SQL, Git, FastAPI) against an ML Engineer job also asking for statistics and Docker scores **61.6/100 (good)** — cosine 0.48, skill coverage 7/9, missing skills `docker, statistics`, with the tip *"Job mein jo skills missing hain wo seekhein ya resume mein wazeh likhein: docker, statistics."*

## Quickstart

```bash
git clone https://github.com/httpstalha/ai-resume-job-matcher-pakistan.git
cd ai-resume-job-matcher-pakistan
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# API
uvicorn resume_job_matcher.api:app --app-dir src --reload
# → http://localhost:8000/docs

# Streamlit UI
streamlit run app.py

# Tests + offline evaluation (exactly what CI runs)
python -m pytest -q
python eval/run_eval.py
```

Or with Docker:

```bash
docker compose up --build
# API → http://localhost:8000   UI → http://localhost:8501
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status and skills-dictionary size |
| `GET` | `/skills` | Full skills catalogue (skill, category, aliases) |
| `POST` | `/match` | One resume + one job → explainable score |
| `POST` | `/rank-jobs` | One resume + many jobs → ranked jobs, best first |
| `POST` | `/rank-candidates` | One job + many resumes → ranked candidates, best first |

Texts shorter than 30 characters are rejected with `422` — a two-word "resume" cannot be matched meaningfully.

```bash
curl -X POST http://localhost:8000/match \
  -H "Content-Type: application/json" \
  -d '{
    "resume_text": "Ali from Lahore. BS in Computer Science. 2 years of experience building machine learning models with Python, pandas, scikit-learn and SQL. Skills: python, machine learning, pandas, numpy, sql, git, fastapi.",
    "job_text": "Machine Learning Engineer required in Lahore. Required skills: python, machine learning, scikit-learn, pandas, numpy, sql, git, statistics, docker. Minimum 2 years of experience. Education: BS in Computer Science."
  }'
```

Response (abridged):

```json
{
  "score": 61.59,
  "verdict": "good",
  "tfidf_cosine": 0.4835,
  "skill_coverage": 0.7778,
  "matched_skills": ["git", "machine learning", "numpy", "pandas", "python", "scikit-learn", "sql"],
  "missing_skills": ["docker", "statistics"],
  "extra_skills": ["fastapi"],
  "top_terms": ["learning", "machine", "machine learning", "pandas", "python"],
  "experience_gap_years": 0.0,
  "degree_meets_requirement": true,
  "tips_en": ["Add or learn the missing skills the job asks for: docker, statistics. ..."],
  "tips_roman_urdu": ["Job mein jo skills missing hain wo seekhein ya resume mein wazeh likhein: docker, statistics."]
}
```

## CLI

```bash
# Score one resume against one job (files or inline text)
PYTHONPATH=src python -m resume_job_matcher.cli match \
  --resume-file cv.txt --job-file job.txt

# Rank the bundled sample jobs for a resume
PYTHONPATH=src python -m resume_job_matcher.cli rank-jobs \
  --resume-file cv.txt --jobs-csv data/jobs.csv --top 5

# List the skills dictionary
PYTHONPATH=src python -m resume_job_matcher.cli skills
```

Add `--json` to `match` / `rank-jobs` for machine-readable output. Installing the package (`pip install .`) also provides a `resume-job-matcher` command.

## Evaluation

`eval/run_eval.py` generates a fresh synthetic set with a seed disjoint from the sample data (seed 9000 vs 42): **120 resumes and 32 jobs across 8 roles** (ML engineer, web developer, data analyst, digital marketer, mobile developer, accountant, graphic designer, customer support), then measures ranking quality in both directions.

| Metric (synthetic data) | Rank jobs for a resume | Rank candidates for a job |
|---|---|---|
| Top-1 accuracy (correct role first) | 1.000 | 1.000 |
| Hit@3 (correct role in top 3) | 1.000 | 1.000 |
| MRR | 1.000 | 1.000 |

Mean score of same-role pairs: **55.6**; different-role pairs: **6.2** — a wide, healthy separation.

> ⚠️ **Read these numbers honestly:** the synthetic resumes and jobs are generated from shared role templates, so they share vocabulary by construction and perfect ranking is expected. These metrics verify that the pipeline (tokenisation → TF-IDF → skills → ranking) behaves correctly end to end; they say **nothing** about accuracy on real resumes, where wording varies far more. Real validation needs labelled real resume/job pairs and human screening outcomes. This tool supports — and does not replace — human screening.

Regenerate the sample data any time (deterministic, seed 42):

```bash
python scripts/generate_data.py   # writes data/resumes.csv, data/jobs.csv, data/pairs.csv
```

## Project structure

```
ai-resume-job-matcher-pakistan/
├── app.py                          # Streamlit UI
├── data/
│   ├── resumes.csv                 # 80 synthetic resumes (8 roles × 10)
│   ├── jobs.csv                    # 24 synthetic jobs (8 roles × 3)
│   └── pairs.csv                   # 1,920 labelled resume/job pairs
├── eval/
│   └── run_eval.py                 # ranking evaluation → results.json
├── scripts/
│   └── generate_data.py            # regenerate data/ (seeded)
├── src/resume_job_matcher/
│   ├── api.py                      # FastAPI app
│   ├── cli.py                      # match / rank-jobs / skills
│   ├── config.py                   # env settings (weights, seed)
│   ├── data.py                     # synthetic data generator
│   ├── matcher.py                  # scoring, verdicts, ranking, tips
│   ├── schemas.py                  # pydantic request/response models
│   ├── skills.py                   # 83-skill dictionary + extraction
│   └── text.py                     # tokeniser + TF-IDF + cosine (from scratch)
└── tests/                          # 90 tests
```

## Tech stack

- **Core:** pure Python 3.12 standard library — zero dependencies for matching itself
- **API:** FastAPI + pydantic + uvicorn
- **UI:** Streamlit
- **Tests:** pytest (90 tests: TF-IDF maths on known examples, cosine properties, skill aliases/boundaries, scoring bands, ranking tie-breaks, experience/education extraction, API validation, CLI, data determinism)
- **CI:** GitHub Actions — tests + offline evaluation on every push

## Limitations and roadmap

- **Synthetic data only.** No real resumes were used; real-world accuracy is unmeasured. Next step: evaluate on labelled real (consented, anonymised) resume/job pairs.
- **Keyword-based.** TF-IDF + a skills dictionary cannot judge project quality, communication, or culture fit — and can be gamed by keyword stuffing (sublinear TF and coverage caps only blunt this). Human review stays essential.
- **Plain text in.** PDF/DOCX parsing is not included yet; paste text or convert first. A parser layer is the natural next addition.
- **Dictionary coverage.** 83 skills cover common Pakistani tech/business roles; niche skills outside the dictionary only count through TF-IDF similarity. The dictionary is one file (`skills.py`) and easy to extend.
- **No fairness auditing yet.** Before any real screening use, scores should be checked for bias across gender, city, university and language background.

## Author

**Muhammad Talha Mazhar** — founder of [Pytensa](https://github.com/httpstalha), Bahawalpur, Pakistan. Building AI & automation projects with Python, one project a day.

- GitHub: [@httpstalha](https://github.com/httpstalha)

## License

MIT — see [LICENSE](LICENSE).
