"""Pydantic request/response schemas with input validation."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

MIN_TEXT_LENGTH = 30
MAX_TEXT_LENGTH = 50_000


def _validate_text(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) < MIN_TEXT_LENGTH:
        raise ValueError(
            f"text is too short: provide at least {MIN_TEXT_LENGTH} "
            "characters of real resume/job text"
        )
    if len(cleaned) > MAX_TEXT_LENGTH:
        raise ValueError(f"text is too long: maximum {MAX_TEXT_LENGTH} characters")
    return cleaned


class MatchRequest(BaseModel):
    resume_text: str
    job_text: str

    _check_resume = field_validator("resume_text")(
        classmethod(lambda cls, v: _validate_text(v))
    )
    _check_job = field_validator("job_text")(
        classmethod(lambda cls, v: _validate_text(v))
    )


class ItemInput(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    title: str = Field(default="", max_length=300)
    text: str

    _check_text = field_validator("text")(
        classmethod(lambda cls, v: _validate_text(v))
    )


class RankJobsRequest(BaseModel):
    resume_text: str
    jobs: list[ItemInput] = Field(min_length=1, max_length=100)

    _check_resume = field_validator("resume_text")(
        classmethod(lambda cls, v: _validate_text(v))
    )


class RankCandidatesRequest(BaseModel):
    job_text: str
    candidates: list[ItemInput] = Field(min_length=1, max_length=100)

    _check_job = field_validator("job_text")(
        classmethod(lambda cls, v: _validate_text(v))
    )


class MatchResponse(BaseModel):
    score: float
    verdict: str
    tfidf_cosine: float
    skill_coverage: float | None
    matched_skills: list[str]
    missing_skills: list[str]
    extra_skills: list[str]
    top_terms: list[str]
    resume_experience_years: float | None
    job_experience_years: float | None
    experience_gap_years: float | None
    resume_degree: str | None
    job_degree: str | None
    degree_meets_requirement: bool | None
    tips_en: list[str]
    tips_roman_urdu: list[str]


class RankedItemResponse(MatchResponse):
    id: str
    title: str


class HealthResponse(BaseModel):
    status: str
    skills_in_dictionary: int
    note: str


class SkillInfoResponse(BaseModel):
    skill: str
    category: str
    aliases: list[str]
