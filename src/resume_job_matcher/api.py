"""FastAPI app: offline resume <-> job matching.

Endpoints:
    GET  /health            service status
    GET  /skills            skills dictionary catalogue
    POST /match             one resume + one job -> explainable score
    POST /rank-jobs         one resume + many jobs -> ranked jobs
    POST /rank-candidates   one job + many resumes -> ranked candidates
"""

from __future__ import annotations

from fastapi import FastAPI

from resume_job_matcher import __version__
from resume_job_matcher.config import get_settings
from resume_job_matcher.matcher import match, rank_candidates, rank_jobs
from resume_job_matcher.schemas import (
    HealthResponse,
    MatchRequest,
    MatchResponse,
    RankCandidatesRequest,
    RankedItemResponse,
    RankJobsRequest,
    SkillInfoResponse,
)
from resume_job_matcher.skills import SKILLS, skill_catalog

app = FastAPI(
    title="AI Resume–Job Matcher — Pakistan",
    description=(
        "Offline, explainable resume/job matching (TF-IDF from scratch "
        "+ curated skills dictionary). Supports human screening; it "
        "does not replace it."
    ),
    version=__version__,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        skills_in_dictionary=len(SKILLS),
        note="Fully offline. Supports human screening, does not replace it.",
    )


@app.get("/skills", response_model=list[SkillInfoResponse])
def skills() -> list[SkillInfoResponse]:
    return [SkillInfoResponse(**entry) for entry in skill_catalog()]  # type: ignore[arg-type]


@app.post("/match", response_model=MatchResponse)
def match_endpoint(request: MatchRequest) -> MatchResponse:
    result = match(request.resume_text, request.job_text, get_settings())
    return MatchResponse(**result.to_dict())  # type: ignore[arg-type]


@app.post("/rank-jobs", response_model=list[RankedItemResponse])
def rank_jobs_endpoint(request: RankJobsRequest) -> list[RankedItemResponse]:
    jobs = [job.model_dump() for job in request.jobs]
    ranked = rank_jobs(request.resume_text, jobs, get_settings())
    return [RankedItemResponse(**item.to_dict()) for item in ranked]  # type: ignore[arg-type]


@app.post("/rank-candidates", response_model=list[RankedItemResponse])
def rank_candidates_endpoint(
    request: RankCandidatesRequest,
) -> list[RankedItemResponse]:
    candidates = [c.model_dump() for c in request.candidates]
    ranked = rank_candidates(request.job_text, candidates, get_settings())
    return [RankedItemResponse(**item.to_dict()) for item in ranked]  # type: ignore[arg-type]
