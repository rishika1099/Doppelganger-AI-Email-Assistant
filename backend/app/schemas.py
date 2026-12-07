"""API request/response models."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Tone = Literal["default", "formal", "friendly", "concise", "enthusiastic"]


class ThreadMessage(BaseModel):
    sender: str = ""
    body: str = Field(..., max_length=20_000)


class EmailRequest(BaseModel):
    subject: str = Field("", max_length=1_000)
    sender: str = Field("", max_length=500)
    body: str = Field(..., min_length=1, max_length=20_000, description="The message being replied to")
    thread: list[ThreadMessage] = Field(
        default_factory=list, max_length=20, description="Earlier messages in the thread, oldest first"
    )
    tone: Tone = "default"
    instructions: str = Field("", max_length=1_000, description="Optional steer, e.g. 'decline politely'")
    user_name: str | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "subject": "Quick chat about the ML internship",
                "sender": "recruiter@company.com",
                "body": "Hi! Could you send over your resume and let me know when you are free for a call?",
                "tone": "default",
            }
        }
    }


class ExampleSource(BaseModel):
    id: str
    subject: str
    score: float
    intents: list[str]
    artifacts: list[str]
    preview: str


class KnowledgeSource(BaseModel):
    text: str
    score: float


class Sources(BaseModel):
    examples: list[ExampleSource] = []
    knowledge: list[KnowledgeSource] = []


class Classification(BaseModel):
    intents: list[str]
    artifacts: list[str]
    topic: str = ""
    method: str = "hybrid"
    agreement: float = 1.0


class ReplyResponse(BaseModel):
    draft_reply: str
    intents: list[str]
    artifacts: list[str]
    topic: str = ""
    confidence: float
    confidence_breakdown: dict[str, float]
    auto_send: bool
    sources: Sources
    warnings: list[str] = []
    attachments: list[str] = []  # artifact keys with a local file to attach (GET /api/attachments/{key})
    provider: str
    model: str
    latency_ms: int
    cached: bool = False
    draft_id: str = ""
    strategy: str = ""
    reward: float = 0.0
    candidates_considered: int = 1


class FeedbackRequest(BaseModel):
    """A reply the user actually sent (after editing). Stored so future drafts learn the user's style."""

    subject: str = ""
    sender: str = ""
    body: str = Field(..., min_length=1, max_length=20_000)
    final_reply: str = Field(..., min_length=1, max_length=20_000)
    intents: list[str] = []
    artifacts: list[str] = []
    topic: str = ""
    draft_id: str = Field("", description="draft_id from /generate-reply; lets the bandit learn from your edits")
    save_as_example: bool = False


class FeedbackResponse(BaseModel):
    stored: bool
    example_id: str
    total_examples: int
    reward: float | None = None
    strategy: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    provider: str
    model: str
    llm_reachable: bool
    embedding_backend: str
    examples_indexed: int
    knowledge_indexed: int
