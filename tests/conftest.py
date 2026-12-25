import os

os.environ.setdefault("GROQ_API_KEY", "test-key")

import pytest
from fastapi.testclient import TestClient

from podmemory.main import app


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    """Keep the URL guard offline: every name resolves to one public address."""

    async def resolve(host, port):
        return ["93.184.215.14"]

    monkeypatch.setattr("podmemory.services.url_guard.resolve", resolve)
