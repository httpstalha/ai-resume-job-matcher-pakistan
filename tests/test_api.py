"""API happy paths and validation errors."""

from __future__ import annotations

from tests.profiles import ACCOUNTANT_RESUME, ML_JOB, ML_RESUME, WEB_JOB


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["skills_in_dictionary"] > 50


def test_skills_catalogue(client):
    response = client.get("/skills")
    assert response.status_code == 200
    skills = {entry["skill"] for entry in response.json()}
    assert {"python", "machine learning", "flutter", "excel"} <= skills


def test_match_happy_path(client):
    response = client.post(
        "/match", json={"resume_text": ML_RESUME, "job_text": ML_JOB}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["score"] >= 50
    assert body["verdict"] in {"strong", "good"}
    assert "python" in body["matched_skills"]
    assert body["tips_roman_urdu"]


def test_match_rejects_too_short_resume(client):
    response = client.post(
        "/match", json={"resume_text": "python dev", "job_text": ML_JOB}
    )
    assert response.status_code == 422


def test_match_rejects_empty_job(client):
    response = client.post(
        "/match", json={"resume_text": ML_RESUME, "job_text": "   "}
    )
    assert response.status_code == 422


def test_rank_jobs_endpoint(client):
    response = client.post(
        "/rank-jobs",
        json={
            "resume_text": ML_RESUME,
            "jobs": [
                {"id": "web", "title": "Web", "text": WEB_JOB},
                {"id": "ml", "title": "ML", "text": ML_JOB},
            ],
        },
    )
    assert response.status_code == 200
    assert [item["id"] for item in response.json()] == ["ml", "web"]


def test_rank_candidates_endpoint(client):
    response = client.post(
        "/rank-candidates",
        json={
            "job_text": ML_JOB,
            "candidates": [
                {"id": "acc", "title": "Fatima", "text": ACCOUNTANT_RESUME},
                {"id": "ml", "title": "Ali", "text": ML_RESUME},
            ],
        },
    )
    assert response.status_code == 200
    assert [item["id"] for item in response.json()] == ["ml", "acc"]


def test_rank_jobs_rejects_empty_list(client):
    response = client.post(
        "/rank-jobs", json={"resume_text": ML_RESUME, "jobs": []}
    )
    assert response.status_code == 422


def test_rank_jobs_rejects_short_job_text(client):
    response = client.post(
        "/rank-jobs",
        json={
            "resume_text": ML_RESUME,
            "jobs": [{"id": "x", "title": "X", "text": "short"}],
        },
    )
    assert response.status_code == 422
