"""FastAPI app. Run with:  uvicorn app.main:app --app-dir backend --port 8001"""
from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app import __version__
from app.config import Settings
from app.llm import LLMError, LLMProvider, build_provider
from app.pipeline import ReplyPipeline
from app.profile import Profile
from app.retrieval.embedder import build_embedder
from app.retrieval.knowledge_base import KnowledgeBase
from app.schemas import (
    Classification,
    EmailRequest,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ReplyResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")


def build_pipeline(settings: Settings, llm: LLMProvider | None = None) -> ReplyPipeline:
    profile = Profile.load(settings.profile_path)
    embedder = build_embedder(settings.embedding_backend, settings.embedding_model)
    kb = KnowledgeBase(embedder, settings.data_dir, settings.user_examples_path, profile.facts)
    llm = llm or build_provider(
        settings.llm_provider,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_s,
        rate_limit_rpm=settings.llm_rate_limit_rpm,
    )
    logger.info("Profile: %s | LLM: %s/%s | embedder: %s", profile.name, llm.name, llm.model, embedder.name)
    return ReplyPipeline(settings, profile, kb, llm)


def create_app(settings: Settings | None = None, llm: LLMProvider | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = build_pipeline(settings, llm)
        yield

    app = FastAPI(title="AI Email Assistant (Doppelgänger)", version=__version__, lifespan=lifespan)

    # The extension calls the API from its background service worker (origin chrome-extension://<id>).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_origin_regex=None if settings.cors_origins else r"^(chrome-extension://[a-p]{32}|http://(localhost|127\.0\.0\.1)(:\d+)?)$",
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    def require_token(x_api_key: str | None = Header(default=None)) -> None:
        if settings.api_token and not secrets.compare_digest(x_api_key or "", settings.api_token):
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")

    def pipeline(request: Request) -> ReplyPipeline:
        return request.app.state.pipeline

    @app.exception_handler(LLMError)
    async def llm_error(_: Request, exc: LLMError):
        return JSONResponse(status_code=502, content={"detail": "The model service is unavailable. Please try again."})

    @app.get("/api/health", response_model=HealthResponse)
    async def health(p: ReplyPipeline = Depends(pipeline)):
        reachable = await p.llm.health()
        return HealthResponse(
            status="ok" if reachable else "degraded",
            version=__version__,
            provider=p.llm.name,
            model=p.llm.model,
            llm_reachable=reachable,
            embedding_backend=p.kb.embedder.name,
            examples_indexed=len(p.kb.examples),
            knowledge_indexed=len(p.kb.knowledge),
        )

    @app.get("/api/profile", dependencies=[Depends(require_token)])
    async def profile(p: ReplyPipeline = Depends(pipeline)):
        return p.profile.public_view()

    @app.get("/api/attachments/{key}", dependencies=[Depends(require_token)])
    async def attachment(key: str, p: ReplyPipeline = Depends(pipeline)):
        # Only files named in the profile are served; the key is never used as a path.
        art = p.profile.artifacts.get(key)
        if art is None or not art.attachable:
            raise HTTPException(status_code=404, detail="No file for this artifact.")
        return FileResponse(art.file, filename=art.file.name, media_type="application/pdf"
                            if art.file.suffix.lower() == ".pdf" else None)

    @app.post("/api/classify", response_model=Classification, dependencies=[Depends(require_token)])
    async def classify_email(req: EmailRequest, p: ReplyPipeline = Depends(pipeline)):
        from app.classifier import classify
        from app.pipeline import clean_email_text

        query = f"{req.subject}\n{clean_email_text(req.body)}"
        neighbors = [(ex, h.dense) for ex, h in p.kb.search_examples(query, 5)]
        return await classify(query, neighbors, p.llm, p.profile, settings.classifier_mode)

    @app.post("/api/generate-reply", response_model=ReplyResponse, dependencies=[Depends(require_token)])
    async def generate_reply(req: EmailRequest, p: ReplyPipeline = Depends(pipeline),
                             x_no_cache: str | None = Header(default=None)):
        return await p.generate(req, use_cache=not x_no_cache)

    @app.post("/api/feedback", response_model=FeedbackResponse, dependencies=[Depends(require_token)])
    async def feedback(fb: FeedbackRequest, p: ReplyPipeline = Depends(pipeline)):
        learned = p.learn_from_feedback(fb)
        ex = p.add_feedback(fb) if fb.save_as_example else None
        return FeedbackResponse(
            stored=ex is not None,
            example_id=ex.id if ex else "",
            total_examples=len(p.kb.examples),
            reward=learned[0] if learned else None,
            strategy=learned[1] if learned else None,
        )

    @app.get("/api/learning", dependencies=[Depends(require_token)])
    async def learning(p: ReplyPipeline = Depends(pipeline)):
        """What the bandit has learned so far, and how much preference data is ready for DPO."""
        return {"enabled": settings.learning, "pinned_strategy": settings.strategy or None,
                "strategies": p.bandit.summary(), "preference_pairs": p.preference_count(),
                "user_examples": sum(ex.source == "user" for ex in p.kb.examples)}

    return app


app = create_app()
