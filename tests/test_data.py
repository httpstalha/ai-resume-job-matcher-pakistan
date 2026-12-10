"""Synthetic data generation: determinism, shape, labels."""

from __future__ import annotations

from resume_job_matcher.data import ROLES, generate_dataset
from resume_job_matcher.matcher import rank_jobs
from resume_job_matcher.skills import extract_skills


def test_dataset_is_deterministic():
    first = generate_dataset(seed=42, resumes_per_role=3, jobs_per_role=2)
    second = generate_dataset(seed=42, resumes_per_role=3, jobs_per_role=2)
    assert first == second


def test_different_seed_gives_different_data():
    first = generate_dataset(seed=42, resumes_per_role=3, jobs_per_role=2)
    other = generate_dataset(seed=7, resumes_per_role=3, jobs_per_role=2)
    assert first["resumes"] != other["resumes"]


def test_dataset_shape_and_roles():
    dataset = generate_dataset(seed=42, resumes_per_role=4, jobs_per_role=2)
    assert len(dataset["resumes"]) == 4 * len(ROLES)
    assert len(dataset["jobs"]) == 2 * len(ROLES)
    assert {r["role"] for r in dataset["resumes"]} == set(ROLES)
    assert len(dataset["pairs"]) == len(dataset["resumes"]) * len(dataset["jobs"])


def test_pair_labels_are_consistent():
    dataset = generate_dataset(seed=42, resumes_per_role=2, jobs_per_role=1)
    for pair in dataset["pairs"]:
        expected = "1" if pair["resume_role"] == pair["job_role"] else "0"
        assert pair["same_role"] == expected


def test_generated_texts_contain_detectable_skills():
    dataset = generate_dataset(seed=42, resumes_per_role=2, jobs_per_role=1)
    for item in dataset["resumes"] + dataset["jobs"]:
        assert len(extract_skills(item["text"])) >= 3


def test_ranking_recovers_role_on_synthetic_sample():
    dataset = generate_dataset(seed=123, resumes_per_role=5, jobs_per_role=2)
    job_role = {job["id"]: job["role"] for job in dataset["jobs"]}
    correct = sum(
        job_role[rank_jobs(r["text"], dataset["jobs"])[0].item_id] == r["role"]
        for r in dataset["resumes"]
    )
    # Synthetic sanity check only — not a real-world accuracy claim.
    assert correct / len(dataset["resumes"]) >= 0.8
