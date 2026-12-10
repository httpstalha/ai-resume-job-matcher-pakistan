"""Offline evaluation on synthetic labelled data.

Generates resumes and jobs with a seed disjoint from the sample data
(seed 42), then checks ranking quality:

- **top-1 accuracy**: share of resumes whose best-ranked job is from
  the resume's own role (and, symmetrically, jobs whose best-ranked
  candidate is from the job's role).
- **hit@3**: share with a same-role item inside the top 3.
- **MRR**: mean reciprocal rank of the first same-role item.
- Mean score of same-role vs different-role pairs.

Writes ``eval/results.json``.

IMPORTANT: all data is synthetic and template-generated. These numbers
measure ranking behaviour on that synthetic data only — they are NOT
real-world hiring accuracy. The tool supports human screening; it
does not replace it.

Run from the repository root::

    python eval/run_eval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from resume_job_matcher.data import ROLES, generate_dataset  # noqa: E402
from resume_job_matcher.matcher import match, rank_candidates, rank_jobs  # noqa: E402

EVAL_SEED = 9000  # disjoint from the sample-data seed (42)
RESUMES_PER_ROLE = 15
JOBS_PER_ROLE = 4


def _ranking_metrics(ranked_roles: list[list[str]], true_roles: list[str]):
    top1 = hit3 = 0
    reciprocal_ranks: list[float] = []
    for roles, true_role in zip(ranked_roles, true_roles):
        if roles and roles[0] == true_role:
            top1 += 1
        if true_role in roles[:3]:
            hit3 += 1
        for position, role in enumerate(roles, start=1):
            if role == true_role:
                reciprocal_ranks.append(1.0 / position)
                break
        else:
            reciprocal_ranks.append(0.0)
    n = len(true_roles)
    return {
        "top1_accuracy": round(top1 / n, 4),
        "hit_at_3": round(hit3 / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "n": n,
    }


def main() -> None:
    dataset = generate_dataset(
        seed=EVAL_SEED,
        resumes_per_role=RESUMES_PER_ROLE,
        jobs_per_role=JOBS_PER_ROLE,
    )
    resumes, jobs = dataset["resumes"], dataset["jobs"]
    job_role_by_id = {job["id"]: job["role"] for job in jobs}
    resume_role_by_id = {r["id"]: r["role"] for r in resumes}

    # Direction 1: rank jobs for each resume.
    ranked_job_roles = [
        [job_role_by_id[item.item_id] for item in rank_jobs(r["text"], jobs)]
        for r in resumes
    ]
    jobs_for_resume = _ranking_metrics(
        ranked_job_roles, [r["role"] for r in resumes]
    )

    # Direction 2: rank candidates for each job.
    ranked_candidate_roles = [
        [
            resume_role_by_id[item.item_id]
            for item in rank_candidates(job["text"], resumes)
        ]
        for job in jobs
    ]
    candidates_for_job = _ranking_metrics(
        ranked_candidate_roles, [job["role"] for job in jobs]
    )

    # Score separation: same-role pairs should score far above others.
    same_scores: list[float] = []
    different_scores: list[float] = []
    for resume in resumes[::3]:  # every 3rd resume keeps this fast
        for job in jobs:
            score = match(resume["text"], job["text"]).score
            if resume["role"] == job["role"]:
                same_scores.append(score)
            else:
                different_scores.append(score)

    results = {
        "dataset": "synthetic labelled (template-generated, disjoint seed)",
        "eval_seed": EVAL_SEED,
        "roles": sorted(ROLES),
        "resumes": len(resumes),
        "jobs": len(jobs),
        "rank_jobs_for_resume": jobs_for_resume,
        "rank_candidates_for_job": candidates_for_job,
        "mean_score_same_role": round(sum(same_scores) / len(same_scores), 2),
        "mean_score_different_role": round(
            sum(different_scores) / len(different_scores), 2
        ),
        "note": (
            "Synthetic-data ranking quality only — not real-world "
            "hiring accuracy. Supports human screening, does not "
            "replace it."
        ),
    }

    print(f"Synthetic evaluation: {len(resumes)} resumes, {len(jobs)} jobs, "
          f"{len(ROLES)} roles (seed {EVAL_SEED})")
    print(f"Rank jobs for a resume   : top-1 {jobs_for_resume['top1_accuracy']:.3f} "
          f"hit@3 {jobs_for_resume['hit_at_3']:.3f} MRR {jobs_for_resume['mrr']:.3f}")
    print(f"Rank candidates for a job: top-1 {candidates_for_job['top1_accuracy']:.3f} "
          f"hit@3 {candidates_for_job['hit_at_3']:.3f} MRR {candidates_for_job['mrr']:.3f}")
    print(f"Mean score same-role {results['mean_score_same_role']} vs "
          f"different-role {results['mean_score_different_role']}")
    print("Note: synthetic-data numbers only — not real-world hiring accuracy.")

    out = Path(__file__).resolve().parent / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
