"""Shared fixtures."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from resume_job_matcher.api import app


@pytest.fixture(scope="session")
def client() -> TestClient:
    return TestClient(app)
