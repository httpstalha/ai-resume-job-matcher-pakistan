"""Settings, read from environment variables with working defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Every value has a default, so no .env is needed."""

    random_seed: int = 42
    # Combined score = tfidf_weight * cosine + skill_weight * coverage.
    # The two weights are normalised inside the matcher, so they only
    # need to be positive, not sum to exactly 1.
    tfidf_weight: float = 0.55
    skill_weight: float = 0.45
    # Verdict bands on the 0-100 combined score.
    strong_threshold: float = 70.0
    good_threshold: float = 50.0
    partial_threshold: float = 30.0
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            random_seed=int(os.getenv("RANDOM_SEED", "42")),
            tfidf_weight=float(os.getenv("TFIDF_WEIGHT", "0.55")),
            skill_weight=float(os.getenv("SKILL_WEIGHT", "0.45")),
            api_host=os.getenv("API_HOST", "0.0.0.0"),
            api_port=int(os.getenv("API_PORT", "8000")),
        )


def get_settings() -> Settings:
    return Settings.from_env()
