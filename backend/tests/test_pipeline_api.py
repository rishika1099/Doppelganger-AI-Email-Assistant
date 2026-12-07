import json

from app.classifier import classify
from app.schemas import EmailRequest

REQ = {
    "subject": "Data scientist role",
    "sender": "Jane Smith <jane@acme.com>",
    "body": "Hi! Could you send over your resume for our machine learning role? Also, when are you free for a quick zoom call?",
}


async def test_classifier_uses_llm_json(pipeline, llm, profile):
    llm.responses = ['{"intents": ["send_materials", "schedule"], "artifacts": ["ds_resume"], "topic": "Recruiter"}']
    out = await classify(REQ["body"], [], llm, profile, "hybrid")
    assert out.intents == ["send_materials", "schedule"]
    # "zoom" is literally in the text, so hybrid mode adds it even though the LLM missed it
    assert set(out.artifacts) == {"ds_resume", "zoom_link"}


async def test_classifier_falls_back_on_garbage(llm, profile):
    llm.responses = ["I am not JSON"]
    out = await classify(REQ["body"], [], llm, profile, "hybrid")
    assert out.method == "heuristic-fallback"
    assert "ds_resume" in out.artifacts


async def test_heuristic_mode_makes_no_llm_call(llm, profile):
    await classify(REQ["body"], [], llm, profile, "heuristic")
    assert llm.calls == []


async def test_pipeline_end_to_end(pipeline, llm, profile):
    llm.responses = [
        json.dumps({"intents": ["send_materials", "schedule"], "artifacts": ["ds_resume", "zoom_link"], "topic": "Recruiter/Job Search"}),
        "Hi Jane,\n\nThanks for reaching out! My resume: {{ds_resume}}. Join me here: {{zoom_link}} or see https://made-up.example.com\n\nBest,\nRishika",
    ]
    resp = await pipeline.generate(EmailRequest(**REQ))
    assert profile.artifacts["ds_resume"].value in resp.draft_reply
    assert profile.artifacts["zoom_link"].value in resp.draft_reply
    assert "made-up.example.com" not in resp.draft_reply
    assert resp.auto_send is False  # a warning was raised, never auto-send
    assert resp.sources.examples and 0 <= resp.confidence <= 1
    # Retrieved examples are relevant: they share labels with the query
    assert any("ds_resume" in ex.artifacts for ex in resp.sources.examples)
    # The prompt fenced the email and never exposed raw artifact URLs to the model
    system, prompt, _ = llm.calls[-1]
    assert "<email>" in prompt and profile.artifacts["ds_resume"].value not in prompt + system


async def test_pipeline_cache(pipeline, llm):
    first = await pipeline.generate(EmailRequest(**REQ))
    n_calls = len(llm.calls)
    second = await pipeline.generate(EmailRequest(**REQ))
    assert second.cached and second.draft_reply == first.draft_reply
    assert len(llm.calls) == n_calls


async def test_tone_and_instructions_reach_prompt(pipeline, llm):
    await pipeline.generate(EmailRequest(**REQ, tone="concise", instructions="decline politely"))
    _, prompt, _ = llm.calls[-1]
    assert "decline politely" in prompt and "brief" in prompt


def test_health_and_profile(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["examples_indexed"] > 50
    p = client.get("/api/profile").json()
    assert p["name"] == "Rishika" and any(a["key"] == "calendly" for a in p["artifacts"])


def test_generate_endpoint(client):
    r = client.post("/api/generate-reply", json=REQ)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["draft_reply"].endswith("Rishika")
    assert "ds_resume" in body["artifacts"]


def test_validation_error(client):
    assert client.post("/api/generate-reply", json={"subject": "x"}).status_code == 422


def test_feedback_is_learned(client, settings):
    before = client.get("/api/health").json()["examples_indexed"]
    r = client.post("/api/feedback", json={
        "subject": "Coffee chat about quantum widgets",
        "body": "Want to grab coffee and talk about quantum widgets?",
        "final_reply": "Hi Sam,\n\nQuantum widgets, yes please! Pick a time: https://calendly.com/your-handle/30min\n\nBest regards,\nRishika",
        "intents": ["schedule"], "artifacts": ["calendly"], "save_as_example": True,
    })
    assert r.status_code == 200
    assert r.json()["total_examples"] == before + 1
    stored = settings.user_examples_path.read_text()
    assert "{{calendly}}" in stored  # links are stored as placeholders
    reply = client.post("/api/generate-reply", json={"subject": "quantum widgets", "body": "Coffee about quantum widgets?"}).json()
    assert reply["sources"]["examples"][0]["subject"] == "Coffee chat about quantum widgets"


def test_api_token(settings, llm):
    from app.main import create_app
    from fastapi.testclient import TestClient

    settings.api_token = "s3cret"
    with TestClient(create_app(settings, llm)) as c:
        assert c.post("/api/generate-reply", json=REQ).status_code == 401
        assert c.post("/api/generate-reply", json=REQ, headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/api/health").status_code == 200  # health stays open for the popup


def test_llm_error_maps_to_502(settings):
    from app.llm import LLMError
    from app.main import create_app
    from fastapi.testclient import TestClient

    from tests.conftest import ScriptedLLM

    class Broken(ScriptedLLM):
        async def _complete(self, *a, **k):
            raise LLMError("model offline")

    with TestClient(create_app(settings, Broken())) as c:
        r = c.post("/api/generate-reply", json=REQ)
        assert r.status_code == 502 and "model offline" not in r.json()["detail"]


def test_resume_pdf_is_listed_and_served(settings, llm, tmp_path):
    from app.main import create_app
    from fastapi.testclient import TestClient

    (tmp_path / "resumes").mkdir()
    pdf = tmp_path / "resumes" / "ds.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    text = settings.profile_path.read_text().replace(
        "  ds_resume:\n", "  ds_resume:\n    file: resumes/ds.pdf\n", 1)
    settings.profile_path = tmp_path / "profile.yaml"
    settings.profile_path.write_text(text)
    with TestClient(create_app(settings, llm)) as c:
        body = c.post("/api/generate-reply", json=REQ).json()
        assert body["attachments"] == ["ds_resume"]
        r = c.get("/api/attachments/ds_resume")
        assert r.status_code == 200 and r.content == pdf.read_bytes()
        assert r.headers["content-type"] == "application/pdf"
        assert c.get("/api/attachments/swe_resume").status_code == 404
        assert c.get("/api/attachments/..%2Fprofile.yaml").status_code == 404
