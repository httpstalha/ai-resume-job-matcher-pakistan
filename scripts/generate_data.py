"""Generate the synthetic labelled dataset under ``data/``.

Writes ``data/resumes.csv``, ``data/jobs.csv`` and ``data/pairs.csv``
(labelled resume/job pairs). Deterministic: same seed, same files.

Run from the repository root::

    python scripts/generate_data.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from resume_job_matcher.config import get_settings  # noqa: E402
from resume_job_matcher.data import generate_dataset  # noqa: E402


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def main() -> None:
    seed = get_settings().random_seed
    dataset = generate_dataset(seed=seed, resumes_per_role=10, jobs_per_role=3)
    data_dir = Path(__file__).resolve().parent.parent / "data"
    _write_csv(data_dir / "resumes.csv", dataset["resumes"])
    _write_csv(data_dir / "jobs.csv", dataset["jobs"])
    _write_csv(data_dir / "pairs.csv", dataset["pairs"])
    print(f"Seed {seed}. Synthetic data only — not real applicant data.")


if __name__ == "__main__":
    main()
