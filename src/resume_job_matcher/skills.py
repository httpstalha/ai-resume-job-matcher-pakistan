"""Curated skills dictionary for the Pakistani job market.

Each canonical skill maps to a category and a list of aliases as they
actually appear in Pakistani resumes and job posts ("ml", "js",
"reactjs", "ms excel", ...). Extraction is word-boundary safe: the
alias ``ml`` does not match inside ``html``, and ``java`` does not
match inside ``javascript``.
"""

from __future__ import annotations

import re
from functools import lru_cache

# canonical skill -> (category, [aliases including the canonical name])
SKILLS: dict[str, tuple[str, list[str]]] = {
    # --- Programming languages ---
    "python": ("programming", ["python"]),
    "javascript": ("programming", ["javascript", "js", "java script"]),
    "typescript": ("programming", ["typescript", "ts"]),
    "java": ("programming", ["java"]),
    "c++": ("programming", ["c++", "cpp"]),
    "c#": ("programming", ["c#", "csharp", "c sharp"]),
    "php": ("programming", ["php"]),
    "dart": ("programming", ["dart"]),
    "kotlin": ("programming", ["kotlin"]),
    "swift": ("programming", ["swift"]),
    "sql": ("programming", ["sql", "mysql", "postgresql", "postgres"]),
    "html": ("programming", ["html", "html5"]),
    "css": ("programming", ["css", "css3"]),
    # --- AI / ML / data ---
    "machine learning": ("ai_ml", ["machine learning", "ml"]),
    "deep learning": ("ai_ml", ["deep learning", "dl"]),
    "generative ai": ("ai_ml", ["generative ai", "gen ai", "genai"]),
    "large language models": ("ai_ml", ["large language models", "llm", "llms"]),
    "computer vision": ("ai_ml", ["computer vision", "opencv"]),
    "natural language processing": (
        "ai_ml",
        ["natural language processing", "nlp"],
    ),
    "data analysis": ("data", ["data analysis", "data analytics"]),
    "data science": ("data", ["data science"]),
    "pandas": ("data", ["pandas"]),
    "numpy": ("data", ["numpy"]),
    "scikit-learn": ("ai_ml", ["scikit-learn", "sklearn", "scikit learn"]),
    "tensorflow": ("ai_ml", ["tensorflow"]),
    "pytorch": ("ai_ml", ["pytorch"]),
    "power bi": ("data", ["power bi", "powerbi"]),
    "tableau": ("data", ["tableau"]),
    "excel": ("office", ["excel", "ms excel", "microsoft excel"]),
    "statistics": ("data", ["statistics", "statistical analysis"]),
    "prompt engineering": ("ai_ml", ["prompt engineering"]),
    "rag": ("ai_ml", ["rag", "retrieval augmented generation"]),
    "chatbots": ("ai_ml", ["chatbot", "chatbots", "whatsapp automation"]),
    # --- Web / mobile ---
    "react": ("web", ["react", "reactjs", "react.js"]),
    "next.js": ("web", ["next.js", "nextjs"]),
    "node.js": ("web", ["node.js", "nodejs", "node"]),
    "django": ("web", ["django"]),
    "flask": ("web", ["flask"]),
    "fastapi": ("web", ["fastapi"]),
    "laravel": ("web", ["laravel"]),
    "wordpress": ("web", ["wordpress"]),
    "flutter": ("mobile", ["flutter"]),
    "react native": ("mobile", ["react native"]),
    "android development": ("mobile", ["android development", "android"]),
    "ios development": ("mobile", ["ios development", "ios"]),
    "rest api": ("web", ["rest api", "restful api", "apis", "api development"]),
    "tailwind css": ("web", ["tailwind css", "tailwind"]),
    "bootstrap": ("web", ["bootstrap"]),
    "mongodb": ("data", ["mongodb", "mongo"]),
    "firebase": ("web", ["firebase"]),
    # --- Tools / platforms ---
    "git": ("tools", ["git", "github", "gitlab"]),
    "docker": ("tools", ["docker"]),
    "aws": ("tools", ["aws", "amazon web services"]),
    "linux": ("tools", ["linux"]),
    "figma": ("design", ["figma"]),
    "photoshop": ("design", ["photoshop", "adobe photoshop"]),
    "illustrator": ("design", ["illustrator", "adobe illustrator"]),
    "canva": ("design", ["canva"]),
    "video editing": ("design", ["video editing", "premiere pro", "capcut"]),
    "ui/ux design": ("design", ["ui/ux", "ui ux", "ux design", "ui design"]),
    # --- Marketing / business ---
    "digital marketing": ("marketing", ["digital marketing"]),
    "seo": ("marketing", ["seo", "search engine optimization"]),
    "social media marketing": (
        "marketing",
        ["social media marketing", "social media management", "smm"],
    ),
    "content writing": ("marketing", ["content writing", "copywriting"]),
    "google ads": ("marketing", ["google ads", "google adwords"]),
    "meta ads": ("marketing", ["meta ads", "facebook ads", "instagram ads"]),
    "email marketing": ("marketing", ["email marketing"]),
    "sales": ("business", ["sales", "business development"]),
    "customer support": (
        "business",
        ["customer support", "customer service", "call center"],
    ),
    "accounting": ("finance", ["accounting", "bookkeeping"]),
    "quickbooks": ("finance", ["quickbooks"]),
    "tally": ("finance", ["tally"]),
    "financial reporting": ("finance", ["financial reporting"]),
    "taxation": ("finance", ["taxation", "tax filing", "fbr"]),
    "auditing": ("finance", ["auditing", "audit"]),
    "data entry": ("office", ["data entry"]),
    "ms word": ("office", ["ms word", "microsoft word"]),
    "powerpoint": ("office", ["powerpoint", "ms powerpoint"]),
    "communication": ("soft_skills", ["communication skills", "communication"]),
    "teamwork": ("soft_skills", ["teamwork", "team player"]),
    "project management": ("business", ["project management"]),
    "teaching": ("education", ["teaching", "tutoring"]),
    "english writing": ("soft_skills", ["english writing", "report writing"]),
}


def _alias_pattern(alias: str) -> re.Pattern[str]:
    """Word-boundary-safe pattern for one alias.

    Boundaries are "not a letter/digit" on both sides, which keeps
    ``ml`` out of ``html`` and ``java`` out of ``javascript`` while
    still matching ``c++``, ``c#`` and ``node.js``.
    """
    return re.compile(
        r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])",
        re.IGNORECASE,
    )


# Precompiled once at import: canonical -> [patterns]
_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    canonical: [_alias_pattern(alias) for alias in aliases]
    for canonical, (_category, aliases) in SKILLS.items()
}


@lru_cache(maxsize=4096)
def _extract_skills_cached(text: str) -> frozenset[str]:
    found: set[str] = set()
    for canonical, patterns in _PATTERNS.items():
        if any(pattern.search(text) for pattern in patterns):
            found.add(canonical)
    return frozenset(found)


def extract_skills(text: str) -> set[str]:
    """Return the set of canonical skills mentioned in ``text``.

    Results are cached (ranking re-checks the same texts many times);
    a fresh set is returned so callers can mutate it safely.
    """
    if not text:
        return set()
    return set(_extract_skills_cached(text))


def skill_category(skill: str) -> str:
    """Category of a canonical skill, or ``"other"`` if unknown."""
    entry = SKILLS.get(skill)
    return entry[0] if entry else "other"


def skill_catalog() -> list[dict[str, object]]:
    """The full catalogue, sorted by category then skill name."""
    catalog = [
        {"skill": canonical, "category": category, "aliases": list(aliases)}
        for canonical, (category, aliases) in SKILLS.items()
    ]
    catalog.sort(key=lambda item: (str(item["category"]), str(item["skill"])))
    return catalog
