"""Matching, scoring bands, ranking, experience/education signals."""

from __future__ import annotations

import pytest

from resume_job_matcher.config import Settings
from resume_job_matcher.matcher import (
    extract_degree_level,
    extract_experience_years,
    match,
    rank_candidates,
    rank_jobs,
    verdict_for_score,
)
from tests.profiles import ACCOUNTANT_RESUME, ML_JOB, ML_RESUME, WEB_JOB


def test_strong_match_scores_high():
    result = match(ML_RESUME, ML_JOB)
    assert result.score >= 50
    assert result.verdict in {"strong", "good"}
    assert "python" in result.matched_skills
    assert "docker" in result.missing_skills


def test_mismatched_roles_score_low():
    result = match(ACCOUNTANT_RESUME, ML_JOB)
    assert result.score < 30
    assert result.verdict == "weak"


def test_identical_texts_score_near_100():
    result = match(ML_JOB, ML_JOB)
    assert result.tfidf_cosine == pytest.approx(1.0)
    assert result.skill_coverage == pytest.approx(1.0)
    assert result.score == pytest.approx(100.0)


def test_score_is_weighted_combination():
    result = match(ML_RESUME, ML_JOB)
    expected = 100 * (0.55 * result.tfidf_cosine + 0.45 * result.skill_coverage)
    assert result.score == pytest.approx(expected, abs=0.6)


def test_job_without_known_skills_falls_back_to_tfidf():
    job = "We need a hardworking person for general office duties in Lahore city."
    result = match(ML_RESUME, job)
    assert result.skill_coverage is None
    assert result.score == pytest.approx(100 * result.tfidf_cosine, abs=0.6)


def test_extra_skills_reported():
    result = match(ML_RESUME, WEB_JOB)
    assert "machine learning" in result.extra_skills


def test_top_terms_present_for_similar_texts():
    result = match(ML_RESUME, ML_JOB)
    assert result.top_terms
    assert any("python" in term for term in result.top_terms)


def test_tips_bilingual_when_skills_missing():
    result = match(ML_RESUME, ML_JOB)
    assert result.tips_en
    assert result.tips_roman_urdu
    assert any("docker" in tip for tip in result.tips_en)


@pytest.mark.parametrize(
    "score,expected",
    [(100, "strong"), (70, "strong"), (69.9, "good"), (50, "good"),
     (49.9, "partial"), (30, "partial"), (29.9, "weak"), (0, "weak")],
)
def test_verdict_bands(score, expected):
    assert verdict_for_score(score) == expected


def test_custom_weights_change_score():
    skill_only = match(ML_RESUME, ML_JOB,
                       Settings(tfidf_weight=0.0, skill_weight=1.0))
    assert skill_only.score == pytest.approx(
        100 * skill_only.skill_coverage, abs=0.6
    )


def test_rank_jobs_orders_best_first():
    jobs = [
        {"id": "web", "title": "Web Developer", "text": WEB_JOB},
        {"id": "ml", "title": "ML Engineer", "text": ML_JOB},
    ]
    ranked = rank_jobs(ML_RESUME, jobs)
    assert [r.item_id for r in ranked] == ["ml", "web"]
    assert ranked[0].result.score > ranked[1].result.score


def test_rank_candidates_orders_best_first():
    candidates = [
        {"id": "acc", "title": "Fatima", "text": ACCOUNTANT_RESUME},
        {"id": "ml", "title": "Ali", "text": ML_RESUME},
    ]
    ranked = rank_candidates(ML_JOB, candidates)
    assert [r.item_id for r in ranked] == ["ml", "acc"]


def test_ranking_tie_breaks_by_id_deterministically():
    jobs = [
        {"id": "b-job", "title": "B", "text": ML_JOB},
        {"id": "a-job", "title": "A", "text": ML_JOB},
    ]
    ranked = rank_jobs(ML_RESUME, jobs)
    assert [r.item_id for r in ranked] == ["a-job", "b-job"]
    # Re-running gives the identical order.
    assert [r.item_id for r in rank_jobs(ML_RESUME, jobs)] == ["a-job", "b-job"]


def test_rank_empty_list():
    assert rank_jobs(ML_RESUME, []) == []
    assert rank_candidates(ML_JOB, []) == []


@pytest.mark.parametrize(
    "text,expected",
    [
        ("3 years of experience in Python", 3.0),
        ("5+ years experience required", 5.0),
        ("experience of 2 years", 2.0),
        ("minimum 4 years", 4.0),
        ("2 saal ka tajurba hai", 2.0),
        ("fresh graduate, no experience stated", None),
        ("", None),
    ],
)
def test_extract_experience_years(text, expected):
    assert extract_experience_years(text) == expected


def test_experience_gap_computed():
    result = match(ML_RESUME, ML_JOB.replace("Minimum 2", "Minimum 5"))
    assert result.resume_experience_years == 2.0
    assert result.job_experience_years == 5.0
    assert result.experience_gap_years == 3.0


@pytest.mark.parametrize(
    "text,label",
    [
        ("PhD in Computer Science", "phd"),
        ("M.Phil in Data Science", "master"),
        ("MBA from LUMS", "master"),
        ("BS in Computer Science", "bachelor"),
        ("B.Com graduate", "bachelor"),
        ("Intermediate (F.Sc)", "intermediate"),
        ("hardworking person", None),
    ],
)
def test_extract_degree_level(text, label):
    _level, found = extract_degree_level(text)
    assert found == label


def test_degree_requirement_met_and_unmet():
    assert match(ML_RESUME, ML_JOB).degree_meets_requirement is True
    phd_job = ML_JOB.replace("BS in Computer Science", "PhD in Computer Science")
    assert match(ML_RESUME, phd_job).degree_meets_requirement is False
