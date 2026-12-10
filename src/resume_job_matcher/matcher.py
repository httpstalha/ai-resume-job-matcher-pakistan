"""Explainable resume <-> job matching and ranking.

Combined score (0-100)::

    score = 100 * (w_tfidf * cosine + w_skill * skill_coverage)
                  / (w_tfidf + w_skill)

where ``cosine`` is TF-IDF cosine similarity between the two texts and
``skill_coverage`` is the share of the job's detected skills that also
appear in the resume. If the job text mentions no known skill, the
score falls back to TF-IDF only (coverage is reported as ``None``).

Every result carries its breakdown — matched/missing skills, the terms
contributing most to the similarity, experience/education signals and
concrete improvement tips in English and Roman Urdu — so a human can
see *why* the score is what it is. The tool supports screening; it
does not replace it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from resume_job_matcher.config import Settings
from resume_job_matcher.skills import extract_skills
from resume_job_matcher.text import (
    TfidfVectorizer,
    cosine_similarity,
    top_contributing_terms,
)

# ---------------------------------------------------------------------------
# Experience / education signals
# ---------------------------------------------------------------------------

_EXPERIENCE_PATTERNS = [
    # "3 years of experience", "3+ years experience", "2 yrs exp"
    re.compile(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s*)?"
        r"(?:experience|exp\b)",
        re.IGNORECASE,
    ),
    # "experience of 3 years", "minimum 2 years"
    re.compile(
        r"(?:experience|minimum|min\.?|at least)\s*(?:of\s*)?"
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        re.IGNORECASE,
    ),
    # "3 saal ka tajurba" (Roman Urdu)
    re.compile(r"(\d+(?:\.\d+)?)\s*saal\s*(?:ka\s*)?tajurba", re.IGNORECASE),
]

# (level, label, patterns) — highest matching level wins.
_DEGREE_LEVELS: list[tuple[int, str, list[str]]] = [
    (4, "phd", [r"\bph\.?d\b", r"\bdoctorate\b"]),
    (
        3,
        "master",
        [
            r"\bmaster'?s?\b",
            r"\bm\.?phil\b",
            r"\bmba\b",
            r"\bms\b(?=\s+(?:in|degree|computer|data|software))",
            r"\bm\.?sc\b",
            r"\bm\.?com\b",
            r"\bm\.?a\b",
        ],
    ),
    (
        2,
        "bachelor",
        [
            r"\bbachelor'?s?\b",
            r"\bbs\b(?=\s+(?:in|degree|computer|data|software|engineering))",
            r"\bb\.?sc\b",
            r"\bb\.?com\b",
            r"\bbba\b",
            r"\bbe\b(?=\s+(?:in|degree|computer|software|electrical))",
            r"\bgraduate\b",
        ],
    ),
    (
        1,
        "intermediate",
        [r"\bintermediate\b", r"\bmatric\b", r"\bf\.?sc\b", r"\bfa\b", r"\bics\b"],
    ),
]


def extract_experience_years(text: str) -> float | None:
    """Years of experience mentioned in text, or ``None`` if not stated.

    Takes the largest plausible value (0-50) across known phrasings in
    English and Roman Urdu.
    """
    if not text:
        return None
    values: list[float] = []
    for pattern in _EXPERIENCE_PATTERNS:
        for match in pattern.finditer(text):
            value = float(match.group(1))
            if 0 <= value <= 50:
                values.append(value)
    return max(values) if values else None


def extract_degree_level(text: str) -> tuple[int, str | None]:
    """Highest degree level mentioned: (0-4, label or ``None``)."""
    if not text:
        return 0, None
    for level, label, patterns in _DEGREE_LEVELS:
        if any(re.search(p, text, re.IGNORECASE) for p in patterns):
            return level, label
    return 0, None


# ---------------------------------------------------------------------------
# Match result
# ---------------------------------------------------------------------------


@dataclass
class MatchResult:
    score: float  # 0-100 combined
    verdict: str  # strong | good | partial | weak
    tfidf_cosine: float  # 0-1
    skill_coverage: float | None  # 0-1, None if job lists no known skill
    matched_skills: list[str]
    missing_skills: list[str]
    extra_skills: list[str]  # in resume, not asked for in the job
    top_terms: list[str]
    resume_experience_years: float | None
    job_experience_years: float | None
    experience_gap_years: float | None  # job - resume, if both known
    resume_degree: str | None
    job_degree: str | None
    degree_meets_requirement: bool | None
    tips_en: list[str] = field(default_factory=list)
    tips_roman_urdu: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "score": round(self.score, 2),
            "verdict": self.verdict,
            "tfidf_cosine": round(self.tfidf_cosine, 4),
            "skill_coverage": (
                round(self.skill_coverage, 4)
                if self.skill_coverage is not None
                else None
            ),
            "matched_skills": self.matched_skills,
            "missing_skills": self.missing_skills,
            "extra_skills": self.extra_skills,
            "top_terms": self.top_terms,
            "resume_experience_years": self.resume_experience_years,
            "job_experience_years": self.job_experience_years,
            "experience_gap_years": self.experience_gap_years,
            "resume_degree": self.resume_degree,
            "job_degree": self.job_degree,
            "degree_meets_requirement": self.degree_meets_requirement,
            "tips_en": self.tips_en,
            "tips_roman_urdu": self.tips_roman_urdu,
        }


def verdict_for_score(score: float, settings: Settings | None = None) -> str:
    settings = settings or Settings()
    if score >= settings.strong_threshold:
        return "strong"
    if score >= settings.good_threshold:
        return "good"
    if score >= settings.partial_threshold:
        return "partial"
    return "weak"


def _build_tips(
    missing: list[str],
    coverage: float | None,
    experience_gap: float | None,
    degree_ok: bool | None,
    verdict: str,
) -> tuple[list[str], list[str]]:
    tips_en: list[str] = []
    tips_ru: list[str] = []
    if missing:
        shown = ", ".join(missing[:5])
        tips_en.append(
            f"Add or learn the missing skills the job asks for: {shown}. "
            "If you already have them, name them explicitly in the resume."
        )
        tips_ru.append(
            f"Job mein jo skills missing hain wo seekhein ya resume mein "
            f"wazeh likhein: {shown}."
        )
    if coverage is not None and coverage < 0.5:
        tips_en.append(
            "Less than half of the required skills match — mirror the job "
            "description's exact skill names where they honestly apply."
        )
        tips_ru.append(
            "Required skills ka aadha se bhi kam match ho raha hai — job "
            "description wale skill names resume mein use karein, lekin "
            "sirf wohi jo sach mein aati hain."
        )
    if experience_gap is not None and experience_gap > 0:
        tips_en.append(
            f"The job asks for about {experience_gap:g} more year(s) of "
            "experience than the resume states — highlight internships, "
            "freelance work and projects with dates."
        )
        tips_ru.append(
            f"Job mein takreeban {experience_gap:g} saal zyada tajurba "
            "manga gaya hai — internships, freelance kaam aur projects "
            "dates ke sath wazeh likhein."
        )
    if degree_ok is False:
        tips_en.append(
            "The stated degree is below the job's requirement — if you "
            "hold a higher degree, state it clearly near the top."
        )
        tips_ru.append(
            "Resume mein likhi degree job ki requirement se kam hai — "
            "agar aap ke paas zyada degree hai to upar wazeh likhein."
        )
    if verdict == "strong":
        tips_en.append(
            "Strong match — tailor the summary line to this role and apply."
        )
        tips_ru.append(
            "Match strong hai — summary ko is role ke hisab se likh kar "
            "apply karein."
        )
    elif verdict == "weak":
        tips_en.append(
            "Weak match for this role — consider roles closer to your "
            "current skills, or build the missing skills first."
        )
        tips_ru.append(
            "Is role ke liye match weak hai — apni mojooda skills se "
            "qareeb roles dekhein, ya pehle missing skills seekhein."
        )
    return tips_en, tips_ru


def _score_pair(
    resume_text: str,
    job_text: str,
    resume_vector: dict[str, float],
    job_vector: dict[str, float],
    settings: Settings,
) -> MatchResult:
    cosine = cosine_similarity(resume_vector, job_vector)
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_text)
    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)
    extra = sorted(resume_skills - job_skills)

    if job_skills:
        coverage: float | None = len(matched) / len(job_skills)
        total_weight = settings.tfidf_weight + settings.skill_weight
        combined = (
            settings.tfidf_weight * cosine + settings.skill_weight * coverage
        ) / total_weight
    else:
        coverage = None
        combined = cosine
    score = round(100.0 * combined, 2)
    verdict = verdict_for_score(score, settings)

    resume_years = extract_experience_years(resume_text)
    job_years = extract_experience_years(job_text)
    gap = (
        round(job_years - resume_years, 2)
        if resume_years is not None and job_years is not None
        else None
    )
    resume_level, resume_degree = extract_degree_level(resume_text)
    job_level, job_degree = extract_degree_level(job_text)
    degree_ok = (resume_level >= job_level) if job_level > 0 else None

    tips_en, tips_ru = _build_tips(missing, coverage, gap, degree_ok, verdict)
    return MatchResult(
        score=score,
        verdict=verdict,
        tfidf_cosine=round(cosine, 4),
        skill_coverage=round(coverage, 4) if coverage is not None else None,
        matched_skills=matched,
        missing_skills=missing,
        extra_skills=extra,
        top_terms=[t for t, _ in top_contributing_terms(resume_vector, job_vector)],
        resume_experience_years=resume_years,
        job_experience_years=job_years,
        experience_gap_years=gap,
        resume_degree=resume_degree,
        job_degree=job_degree,
        degree_meets_requirement=degree_ok,
        tips_en=tips_en,
        tips_roman_urdu=tips_ru,
    )


def match(
    resume_text: str, job_text: str, settings: Settings | None = None
) -> MatchResult:
    """Score one resume against one job description."""
    settings = settings or Settings()
    vectorizer = TfidfVectorizer()
    resume_vector, job_vector = vectorizer.fit_transform([resume_text, job_text])
    return _score_pair(resume_text, job_text, resume_vector, job_vector, settings)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


@dataclass
class RankedItem:
    item_id: str
    title: str
    result: MatchResult

    def to_dict(self) -> dict[str, object]:
        return {"id": self.item_id, "title": self.title, **self.result.to_dict()}


def _rank(
    anchor_text: str,
    items: list[dict[str, str]],
    anchor_is_resume: bool,
    settings: Settings,
) -> list[RankedItem]:
    """Shared ranking core.

    TF-IDF is fitted on the anchor plus every item together, so terms
    common to all jobs (e.g. "apply now") get low weight. Sorting is
    fully deterministic: score desc, skill coverage desc, cosine desc,
    then item id ascending.
    """
    if not items:
        return []
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(
        [anchor_text] + [item["text"] for item in items]
    )
    anchor_vector, item_vectors = vectors[0], vectors[1:]

    ranked: list[RankedItem] = []
    for item, vector in zip(items, item_vectors):
        if anchor_is_resume:
            result = _score_pair(
                anchor_text, item["text"], anchor_vector, vector, settings
            )
        else:
            result = _score_pair(
                item["text"], anchor_text, vector, anchor_vector, settings
            )
        ranked.append(
            RankedItem(
                item_id=str(item.get("id", "")),
                title=str(item.get("title", "")),
                result=result,
            )
        )
    ranked.sort(
        key=lambda r: (
            -r.result.score,
            -(r.result.skill_coverage or 0.0),
            -r.result.tfidf_cosine,
            r.item_id,
        )
    )
    return ranked


def rank_jobs(
    resume_text: str,
    jobs: list[dict[str, str]],
    settings: Settings | None = None,
) -> list[RankedItem]:
    """Rank job descriptions for one resume, best first.

    Each job is ``{"id": ..., "title": ..., "text": ...}``.
    """
    return _rank(resume_text, jobs, anchor_is_resume=True,
                 settings=settings or Settings())


def rank_candidates(
    job_text: str,
    candidates: list[dict[str, str]],
    settings: Settings | None = None,
) -> list[RankedItem]:
    """Rank candidate resumes for one job description, best first.

    Each candidate is ``{"id": ..., "title": ..., "text": ...}``
    (``title`` typically holds the candidate's name).
    """
    return _rank(job_text, candidates, anchor_is_resume=False,
                 settings=settings or Settings())
