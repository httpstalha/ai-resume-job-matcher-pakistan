"""Command-line interface.

Examples:
    resume-job-matcher match --resume-file cv.txt --job-file job.txt
    resume-job-matcher match --resume-text "..." --job-text "..." --json
    resume-job-matcher rank-jobs --resume-file cv.txt --jobs-csv data/jobs.csv
    resume-job-matcher skills
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from resume_job_matcher.config import get_settings
from resume_job_matcher.matcher import MatchResult, match, rank_jobs
from resume_job_matcher.skills import skill_catalog


def _read_text(file_arg: str | None, text_arg: str | None, label: str) -> str:
    if file_arg:
        return Path(file_arg).read_text(encoding="utf-8")
    if text_arg:
        return text_arg
    raise SystemExit(f"error: provide --{label}-file or --{label}-text")


def _print_result(result: MatchResult, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(result.to_dict(), indent=2))
        return
    print(f"Score      : {result.score:.1f}/100 ({result.verdict})")
    print(f"TF-IDF cos : {result.tfidf_cosine:.3f}")
    coverage = (
        f"{result.skill_coverage:.0%}"
        if result.skill_coverage is not None
        else "n/a (job lists no known skill)"
    )
    print(f"Skill cover: {coverage}")
    print(f"Matched    : {', '.join(result.matched_skills) or '-'}")
    print(f"Missing    : {', '.join(result.missing_skills) or '-'}")
    print(f"Top terms  : {', '.join(result.top_terms) or '-'}")
    for tip in result.tips_en:
        print(f"Tip        : {tip}")
    for tip in result.tips_roman_urdu:
        print(f"Roman Urdu : {tip}")
    print("Note: supports human screening — it does not replace it.")


def _load_jobs_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    jobs: list[dict[str, str]] = []
    for row in rows:
        text = row.get("text") or row.get("description") or ""
        if not text.strip():
            continue
        jobs.append(
            {
                "id": row.get("id") or row.get("job_id") or f"job-{len(jobs)+1}",
                "title": row.get("title") or "",
                "text": text,
            }
        )
    return jobs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="resume-job-matcher",
        description="Offline, explainable resume/job matching for Pakistan.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    match_cmd = sub.add_parser("match", help="Score one resume against one job")
    match_cmd.add_argument("--resume-file")
    match_cmd.add_argument("--resume-text")
    match_cmd.add_argument("--job-file")
    match_cmd.add_argument("--job-text")
    match_cmd.add_argument("--json", action="store_true")

    rank_cmd = sub.add_parser("rank-jobs", help="Rank jobs from a CSV for a resume")
    rank_cmd.add_argument("--resume-file")
    rank_cmd.add_argument("--resume-text")
    rank_cmd.add_argument("--jobs-csv", required=True)
    rank_cmd.add_argument("--top", type=int, default=10)
    rank_cmd.add_argument("--json", action="store_true")

    sub.add_parser("skills", help="List the skills dictionary")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()

    if args.command == "skills":
        for entry in skill_catalog():
            aliases = ", ".join(entry["aliases"])  # type: ignore[arg-type]
            print(f"{entry['skill']:<28} [{entry['category']}]  {aliases}")
        return 0

    if args.command == "match":
        resume = _read_text(args.resume_file, args.resume_text, "resume")
        job = _read_text(args.job_file, args.job_text, "job")
        _print_result(match(resume, job, settings), as_json=args.json)
        return 0

    if args.command == "rank-jobs":
        resume = _read_text(args.resume_file, args.resume_text, "resume")
        jobs = _load_jobs_csv(args.jobs_csv)
        if not jobs:
            print("error: no jobs with text found in CSV", file=sys.stderr)
            return 2
        ranked = rank_jobs(resume, jobs, settings)[: args.top]
        if args.json:
            print(json.dumps([r.to_dict() for r in ranked], indent=2))
        else:
            for position, item in enumerate(ranked, start=1):
                print(
                    f"{position:>2}. [{item.result.score:5.1f}] "
                    f"{item.title or item.item_id} ({item.result.verdict})"
                )
        return 0

    return 2  # pragma: no cover - argparse enforces the choices


if __name__ == "__main__":
    raise SystemExit(main())
