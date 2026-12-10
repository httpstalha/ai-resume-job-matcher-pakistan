"""Synthetic labelled resume/job data for demos and evaluation.

IMPORTANT: every resume and job description here is generated from
templates with a fixed seed. The data exists so the matcher can be
tested and evaluated offline; it is NOT real applicant data, and
evaluation numbers on it are not real-world hiring accuracy.
"""

from __future__ import annotations

import random

ROLES: dict[str, dict[str, object]] = {
    "ml_engineer": {
        "title": "Machine Learning Engineer",
        "core_skills": [
            "python", "machine learning", "scikit-learn", "pandas", "numpy",
            "sql", "git", "statistics",
        ],
        "extra_skills": [
            "deep learning", "pytorch", "tensorflow", "computer vision",
            "natural language processing", "generative ai", "fastapi",
            "docker", "prompt engineering",
        ],
        "degree": "BS in Computer Science",
        "duties": (
            "build and evaluate machine learning models, clean training "
            "data, run experiments and deploy prediction services"
        ),
    },
    "web_developer": {
        "title": "Web Developer",
        "core_skills": [
            "javascript", "html", "css", "react", "node.js", "git",
            "rest api", "sql",
        ],
        "extra_skills": [
            "typescript", "next.js", "tailwind css", "bootstrap",
            "mongodb", "firebase", "wordpress", "php",
        ],
        "degree": "BS in Software Engineering",
        "duties": (
            "build responsive websites and web applications, integrate "
            "APIs, fix bugs and ship features with the product team"
        ),
    },
    "data_analyst": {
        "title": "Data Analyst",
        "core_skills": [
            "sql", "excel", "power bi", "data analysis", "statistics",
            "python", "pandas",
        ],
        "extra_skills": [
            "tableau", "data science", "powerpoint", "financial reporting",
            "communication",
        ],
        "degree": "BS in Data Science",
        "duties": (
            "analyse business data, build dashboards and weekly reports, "
            "and present insights to managers"
        ),
    },
    "digital_marketer": {
        "title": "Digital Marketer",
        "core_skills": [
            "digital marketing", "seo", "social media marketing",
            "content writing", "meta ads", "google ads",
        ],
        "extra_skills": [
            "email marketing", "canva", "video editing", "sales",
            "communication", "english writing",
        ],
        "degree": "BBA in Marketing",
        "duties": (
            "run social media and paid ad campaigns, write content, "
            "track campaign performance and grow online sales"
        ),
    },
    "mobile_developer": {
        "title": "Mobile App Developer",
        "core_skills": [
            "flutter", "dart", "firebase", "rest api", "git",
            "android development",
        ],
        "extra_skills": [
            "react native", "ios development", "kotlin", "ui/ux design",
            "sql",
        ],
        "degree": "BS in Computer Science",
        "duties": (
            "build and publish Android and iOS apps, integrate backend "
            "APIs and fix crash reports from users"
        ),
    },
    "accountant": {
        "title": "Accountant",
        "core_skills": [
            "accounting", "excel", "quickbooks", "financial reporting",
            "taxation",
        ],
        "extra_skills": [
            "auditing", "tally", "data entry", "ms word", "communication",
        ],
        "degree": "B.Com",
        "duties": (
            "maintain ledgers, prepare monthly financial statements, "
            "handle tax filing and reconcile bank accounts"
        ),
    },
    "graphic_designer": {
        "title": "Graphic Designer",
        "core_skills": [
            "photoshop", "illustrator", "figma", "canva", "ui/ux design",
        ],
        "extra_skills": [
            "video editing", "social media marketing", "content writing",
            "communication",
        ],
        "degree": "Bachelor in Graphic Design",
        "duties": (
            "design social media posts, banners and brand material, and "
            "prepare print-ready artwork for clients"
        ),
    },
    "customer_support": {
        "title": "Customer Support Representative",
        "core_skills": [
            "customer support", "communication", "english writing",
            "data entry", "ms word",
        ],
        "extra_skills": [
            "sales", "teamwork", "excel", "chatbots",
        ],
        "degree": "Intermediate",
        "duties": (
            "answer customer calls and WhatsApp messages, resolve order "
            "complaints and update records in the system"
        ),
    },
}

CITIES = [
    "Lahore", "Karachi", "Islamabad", "Bahawalpur", "Multan",
    "Faisalabad", "Rawalpindi", "Peshawar", "Quetta", "Sialkot",
]

_FILLER = [
    "Hardworking and punctual, looking for a long term opportunity.",
    "I am a quick learner and a team player.",
    "Available to join immediately, based in Pakistan.",
    "Mujhe kaam seekhne ka bohat shoq hai aur main mehnati hun.",
    "References available on request.",
]


def _resume_text(rng: random.Random, role_key: str, index: int) -> dict[str, str]:
    role = ROLES[role_key]
    core = list(role["core_skills"])  # type: ignore[arg-type]
    extra = list(role["extra_skills"])  # type: ignore[arg-type]
    # Keep most core skills, add a few extras, occasionally one stray
    # skill from another role (real resumes are messy).
    kept = [s for s in core if rng.random() < 0.85] or core[:3]
    chosen_extra = rng.sample(extra, k=min(len(extra), rng.randint(1, 3)))
    skills = kept + [s for s in chosen_extra if s not in kept]
    if rng.random() < 0.25:
        other = rng.choice([r for r in ROLES if r != role_key])
        stray = rng.choice(list(ROLES[other]["core_skills"]))  # type: ignore[arg-type]
        if stray not in skills:
            skills.append(stray)
    rng.shuffle(skills)
    years = rng.choice([0, 1, 1, 2, 2, 3, 4, 5])
    city = rng.choice(CITIES)
    experience_line = (
        f"{years} years of experience in {role['duties']}."
        if years
        else f"Fresh graduate with internship experience: {role['duties']}."
    )
    text = (
        f"Candidate {index} from {city}. {role['degree']} graduate. "
        f"{experience_line} "
        f"Skills: {', '.join(skills)}. "
        f"{rng.choice(_FILLER)}"
    )
    return {
        "id": f"resume-{role_key}-{index}",
        "title": f"Candidate {index} ({city})",
        "role": role_key,
        "text": text,
    }


def _job_text(rng: random.Random, role_key: str, index: int) -> dict[str, str]:
    role = ROLES[role_key]
    core = list(role["core_skills"])  # type: ignore[arg-type]
    extra = list(role["extra_skills"])  # type: ignore[arg-type]
    required = core + rng.sample(extra, k=min(len(extra), rng.randint(1, 2)))
    years = rng.choice([1, 2, 2, 3])
    city = rng.choice(CITIES)
    text = (
        f"{role['title']} required for a company in {city}. "
        f"Responsibilities: {role['duties']}. "
        f"Required skills: {', '.join(required)}. "
        f"Minimum {years} years of experience. "
        f"Education: {role['degree']} or equivalent. "
        f"Apply with your updated CV."
    )
    return {
        "id": f"job-{role_key}-{index}",
        "title": f"{role['title']} — {city}",
        "role": role_key,
        "text": text,
    }


def generate_dataset(
    seed: int = 42, resumes_per_role: int = 10, jobs_per_role: int = 3
) -> dict[str, list[dict[str, str]]]:
    """Deterministic synthetic dataset.

    Returns ``{"resumes": [...], "jobs": [...], "pairs": [...]}`` where
    each pair is a labelled (resume, job, same_role) example.
    """
    rng = random.Random(seed)
    resumes: list[dict[str, str]] = []
    jobs: list[dict[str, str]] = []
    for role_key in sorted(ROLES):
        for i in range(1, resumes_per_role + 1):
            resumes.append(_resume_text(rng, role_key, i))
        for i in range(1, jobs_per_role + 1):
            jobs.append(_job_text(rng, role_key, i))

    pairs: list[dict[str, str]] = []
    for resume in resumes:
        for job in jobs:
            pairs.append(
                {
                    "resume_id": resume["id"],
                    "job_id": job["id"],
                    "resume_role": resume["role"],
                    "job_role": job["role"],
                    "same_role": "1" if resume["role"] == job["role"] else "0",
                }
            )
    return {"resumes": resumes, "jobs": jobs, "pairs": pairs}
