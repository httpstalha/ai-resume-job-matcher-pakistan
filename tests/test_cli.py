"""CLI: match from text/files, rank-jobs from CSV, skills listing."""

from __future__ import annotations

import csv
import json

from resume_job_matcher.cli import main
from tests.profiles import ML_JOB, ML_RESUME, WEB_JOB


def test_cli_match_text_json(capsys):
    code = main([
        "match", "--resume-text", ML_RESUME, "--job-text", ML_JOB, "--json",
    ])
    assert code == 0
    body = json.loads(capsys.readouterr().out)
    assert body["score"] >= 50
    assert "python" in body["matched_skills"]


def test_cli_match_from_files(tmp_path, capsys):
    resume_file = tmp_path / "cv.txt"
    job_file = tmp_path / "job.txt"
    resume_file.write_text(ML_RESUME, encoding="utf-8")
    job_file.write_text(ML_JOB, encoding="utf-8")
    code = main([
        "match",
        "--resume-file", str(resume_file),
        "--job-file", str(job_file),
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "Score" in out
    assert "Roman Urdu" in out


def test_cli_rank_jobs_from_csv(tmp_path, capsys):
    csv_path = tmp_path / "jobs.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "title", "text"])
        writer.writeheader()
        writer.writerow({"id": "web", "title": "Web Dev", "text": WEB_JOB})
        writer.writerow({"id": "ml", "title": "ML Eng", "text": ML_JOB})
    code = main([
        "rank-jobs",
        "--resume-text", ML_RESUME,
        "--jobs-csv", str(csv_path),
        "--json",
    ])
    assert code == 0
    ranked = json.loads(capsys.readouterr().out)
    assert [item["id"] for item in ranked] == ["ml", "web"]


def test_cli_skills_listing(capsys):
    assert main(["skills"]) == 0
    out = capsys.readouterr().out
    assert "machine learning" in out
    assert "flutter" in out
