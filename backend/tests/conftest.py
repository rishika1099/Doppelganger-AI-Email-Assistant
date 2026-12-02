from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from app.config import ROOT_DIR, Settings
from app.llm.providers import FakeProvider, LLMProvider
from app.main import build_pipeline, create_app
from app.profile import Profile
from fastapi.testclient import TestClient


class ScriptedLLM(LLMProvider):
    """Returns queued responses; falls back to the fake provider's behaviour when the queue is empty."""

    name = "scripted"
    default_model = "scripted-1"

    def __init__(self, responses: list[str] | None = None):
        super().__init__()
        self.responses = list(responses or [])
        self.calls: list[tuple[str, str, bool]] = []
        self._fake = FakeProvider()

    async def _complete(self, system, user, json_mode, temperature, max_tokens):
        self.calls.append((system, user, json_mode))
        if self.responses:
            return self.responses.pop(0)
        return await self._fake._complete(system, user, json_mode, temperature, max_tokens)

    async def health(self) -> bool:
        return True


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    shutil.copytree(ROOT_DIR / "data", data, ignore=shutil.ignore_patterns("user_examples.jsonl"))
    return Settings(
        llm_provider="fake",
        embedding_backend="hashing",
        data_dir=data,
        profile_path=ROOT_DIR / "config" / "profile.example.yaml",
        user_examples_path=data / "user_examples.jsonl",
        strategy="balanced",  # deterministic: one candidate per request
    )


@pytest.fixture
def profile(settings) -> Profile:
    return Profile.load(settings.profile_path)


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()


@pytest.fixture
def pipeline(settings, llm):
    return build_pipeline(settings, llm)


@pytest.fixture
def client(settings, llm):
    with TestClient(create_app(settings, llm)) as c:
        yield c
