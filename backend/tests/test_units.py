import pytest
from app.guard import finalize_reply
from app.llm import extract_json
from app.pipeline import clean_email_text, sender_first_name
from app.retrieval.embedder import HashingEmbedder
from app.retrieval.graph import Example, LabelGraph
from app.retrieval.index import HybridIndex
from app.taxonomy import keyword_artifacts, keyword_intents, normalize_labels


# ---------- JSON extraction ----------
@pytest.mark.parametrize("raw", [
    '{"intents": ["schedule"]}',
    '```json\n{"intents": ["schedule"]}\n```',
    'Sure! Here you go: {"intents": ["schedule"]} hope that helps',
])
def test_extract_json_variants(raw):
    assert extract_json(raw)["intents"] == ["schedule"]


def test_extract_json_raises_without_object():
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_normalize_labels_filters_unknown_and_dupes():
    assert normalize_labels(["Schedule", "schedule", "made_up", 3, "send-materials"],
                            ["schedule", "send_materials"]) == ["schedule", "send_materials"]


# ---------- keyword rules ----------
def test_keyword_rules():
    text = "Could we reschedule our meeting? Also please send your ML resume and LinkedIn."
    intents = keyword_intents(text)
    assert "reschedule" in intents and "schedule" not in intents
    arts = keyword_artifacts(text)
    assert {"ds_resume", "linkedin_profile"} <= set(arts)


def test_resume_artifacts_need_explicit_resume_mention():
    assert "ds_resume" not in keyword_artifacts("We are hiring for a machine learning team.")


# ---------- retrieval ----------
def test_hybrid_index_ranks_relevant_first():
    idx = HybridIndex(HashingEmbedder())
    idx.add(["Can we reschedule our meeting to Friday?", "Please send your data science resume",
             "Feedback on my thesis draft"])
    hits = idx.search("could you share your resume for the data role", k=3)
    assert hits[0].idx == 1
    assert 0 < hits[0].score <= 1


def test_graph_soft_overlap_and_equivalence():
    g = LabelGraph()
    g.add(Example("a", "", "", "", "", ["schedule"], ["calendly"]))
    g.add(Example("b", "", "", "", "", ["send_materials"], ["github"]))
    exact = g.score("a", ["schedule"], ["calendly"])
    equiv = g.score("a", ["reschedule"], ["zoom_link"])
    unrelated = g.score("b", ["schedule"], ["calendly"])
    assert exact == pytest.approx(1.0)
    assert 0 < equiv < exact
    assert unrelated == 0
    assert g.candidates(["reschedule"], []) == {"a"}


# ---------- text helpers ----------
def test_clean_email_text_strips_quoted_history():
    text = "Thanks, see you then.\n\nOn Mon, Jan 1, 2026 at 9:00 AM Bob <b@x.com> wrote:\n> old stuff"
    assert clean_email_text(text) == "Thanks, see you then."


@pytest.mark.parametrize("sender,name", [
    ("Jane Doe <jane@x.com>", "Jane"),
    ("jane.doe@x.com", "Jane"),
    ("noreply@x.com", ""),
    ("Prof. Kim <kim@uni.edu>", "Professor Kim"),
    ("Doe, Jane <jane@x.com>", "Jane"),
    ("", ""),
])
def test_sender_first_name(sender, name):
    assert sender_first_name(sender) == name


# ---------- guard ----------
def test_guard_resolves_placeholders_and_signoff(profile):
    draft = "Here is a draft reply:\n\nHi Jane,\n\nBook a slot here: {{calendly}}.\n\nCheers,\nBot"
    out = finalize_reply(draft, profile, ["calendly"], "")
    assert profile.artifacts["calendly"].value in out.text
    assert out.text.endswith(profile.signature)
    assert not out.text.lower().startswith("here is")
    assert out.used_artifacts == ["calendly"]


def test_guard_removes_invented_links_but_keeps_sender_links(profile):
    draft = "See https://evil.example.com/x and the doc you sent https://docs.example.org/plan ok"
    out = finalize_reply(draft, profile, [], "Here is the plan: https://docs.example.org/plan")
    assert "evil.example.com" not in out.text
    assert "https://docs.example.org/plan" in out.text
    assert any("invented" in w for w in out.warnings)


def test_guard_removes_invented_phone(profile):
    out = finalize_reply("Call me at +1 212 555 9876.", profile, [], "")
    assert "212" not in out.text


def test_guard_appends_missing_artifact(profile):
    out = finalize_reply("Hi,\n\nSure, happy to share.\n\nBest regards,\nRishika", profile, ["github"], "")
    assert profile.artifacts["github"].value in out.text
    assert out.text.endswith(profile.signature)
    assert "github" in out.used_artifacts


def test_guard_drops_unavailable_placeholder(profile):
    out = finalize_reply("Here is the report: {{report}}", profile, ["report"], "")
    assert "{{" not in out.text
    assert any("report" in w for w in out.warnings)


@pytest.mark.parametrize("draft", [
    "Hi,\n\nThanks for your email. I will send it today.",
    "Hi,\n\nI will send it today. Best Regards, Rishika",
    "Hi,\n\nI will send it today.\n\nBest,\nRishika",
    "Hi,\n\nI will send it today.\n\nThank you!",
])
def test_signoff_replaced_but_body_kept(profile, draft):
    out = finalize_reply(draft, profile, [], "").text
    assert "I will send it today." in out
    assert out.endswith(profile.signature) and out.count("Rishika") == 1
    if draft.startswith("Hi,\n\nThanks for your email"):
        assert "Thanks for your email" in out


async def test_vertex_provider_builds_request_and_refreshes_token(monkeypatch):
    import httpx
    from app.llm import providers

    tokens = iter(["old-token", "new-token"])
    monkeypatch.setattr(providers, "_gcloud", lambda *a: next(tokens))
    calls = []

    async def fake_post(self, url, payload, headers=None):
        calls.append((url, payload, headers))
        if headers["Authorization"] == "Bearer old-token":
            req = httpx.Request("POST", url)
            raise httpx.HTTPStatusError("expired", request=req, response=httpx.Response(401, request=req))
        return {"candidates": [{"content": {"parts": [{"text": "Hi there"}]}}]}

    monkeypatch.setattr(providers.LLMProvider, "_post", fake_post)
    llm = providers.build_provider("vertex", project="demo-proj")
    out = await llm.complete("sys", "hello", json_mode=True)

    assert out == "Hi there"
    url, payload, headers = calls[-1]
    assert url == ("https://aiplatform.googleapis.com/v1/projects/demo-proj/locations/global"
                   "/publishers/google/models/gemini-2.5-flash:generateContent")
    assert headers["Authorization"] == "Bearer new-token" and headers["x-goog-user-project"] == "demo-proj"
    assert payload["generationConfig"]["responseMimeType"] == "application/json"
    assert providers.build_provider("vertex", project="p", location="us-central1").endpoint().startswith(
        "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/")


@pytest.mark.parametrize("draft", [
    "Hi,\n\nHere's my resume.\n\nLooking forward to it,\nRishika\n\nBest,\nRishika",
    "Hi,\n\nHere's my resume.\n\nLooking forward to it,\nRishika",
])
def test_reply_never_signs_off_twice(profile, draft):
    out = finalize_reply(draft, profile, [], "").text
    assert out.endswith("Looking forward to it,\nRishika") and out.count("Rishika") == 1
    assert "Here's my resume." in out


def test_reply_tags_copied_from_examples_are_removed(profile):
    draft = "<reply>Hi Sam,\n\nThanks for the reminder.\n\nBest,\nRishika</reply>"
    out = finalize_reply(draft, profile, [], "").text
    assert "<" not in out and ">" not in out
    assert out.startswith("Hi Sam,") and out.count("Rishika") == 1


@pytest.mark.parametrize("text,expected", [
    ("Please send your resume for our Forward Deployed Engineer role.", "fde_resume"),
    ("Could you share your CV for the Machine Learning Engineer opening?", "mle_resume"),
    ("We're hiring an AI Engineer to build LLM apps. Can you send your resume?", "ai_resume"),
    ("Please send your resume for the data scientist role.", "ds_resume"),
    ("We're hiring an AI Product Manager. Could you send your resume?", "aipm_resume"),
    ("Send your resume for our backend software engineer team.", "swe_resume"),
])
def test_one_resume_matches_the_role(text, expected):
    resumes = [k for k in keyword_artifacts(text) if k.endswith("_resume")]
    assert resumes == [expected]


def test_email_address_only_when_asked_for():
    assert "email_address" in keyword_artifacts("What's the best email to reach you?")
    assert "email_address" in keyword_artifacts("Could you share your email address?")
    assert "email_address" not in keyword_artifacts("Thanks for your email yesterday.")


def test_code_samples_get_github_and_portfolio(profile):
    from app.classifier import with_companions
    assert set(with_companions(["github"], profile)) == {"github", "portfolio"}
    assert set(with_companions(["portfolio", "calendly"], profile)) == {"portfolio", "github", "calendly"}


def test_multi_line_signature_kept_once(profile):
    profile.signature = "Best,\nRishika Mamidibathula\nrishika-m.com"
    profile.full_name = "Rishika Mamidibathula"
    for draft in ["Hi Ana,\n\nSounds great!\n\nThanks so much,\nRishika",
                  "Hi Ana,\n\nSounds great!\n\nBest,\nRishika Mamidibathula\n[link]"]:
        out = finalize_reply(draft, profile, [], "").text
        assert out.endswith("Rishika Mamidibathula\nrishika-m.com") and out.count("Rishika") == 1


def test_meeting_requests_get_the_booking_link(profile):
    from app.classifier import with_companions
    assert "calendly" in keyword_artifacts("Are you free for a 30 minute intro call sometime next week?")
    assert with_companions(["ai_resume"], profile, ["schedule", "send_materials"]) == ["ai_resume", "calendly"]
    assert with_companions(["zoom_link"], profile, ["schedule"]) == ["zoom_link"]
    assert with_companions([], profile, ["confirm"]) == []
