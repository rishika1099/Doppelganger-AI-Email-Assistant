import json
import random

from app.guard import finalize_reply
from app.learning import DEFAULT_STRATEGIES, RewardModel, ThompsonBandit, edit_reward
from app.retrieval.embedder import HashingEmbedder
from app.schemas import EmailRequest, FeedbackRequest

REQ = EmailRequest(subject="Quick call?", sender="Jane Doe <jane@acme.com>",
                   body="Hi, can we schedule a quick zoom call this week to talk about the project?")


def test_edit_reward_bounds():
    assert edit_reward("Hi Jane, sounds good.", "Hi Jane, sounds good.") == 1.0
    assert edit_reward("Hi Jane,  sounds\ngood.", "Hi Jane, sounds good.") == 1.0
    assert edit_reward("Hi Jane, sounds good.", "Completely different text written by hand") < 0.2
    mid = edit_reward("Hi Jane, sounds good. See you Friday.", "Hi Jane, sounds great. See you Thursday.")
    assert 0.4 < mid < 0.9


def test_bandit_learns_best_arm(tmp_path):
    bandit = ThompsonBandit(state_path=tmp_path / "b.json", seed=0)
    true_reward = {"balanced": 0.5, "style-heavy": 0.9, "label-precise": 0.4, "best-of-3": 0.6}
    rng = random.Random(1)
    picks = []
    for _ in range(400):
        arm = bandit.select("Recruiter").name
        picks.append(arm)
        bandit.update(arm, min(1, max(0, rng.gauss(true_reward[arm], 0.1))), "Recruiter")
    assert picks[-100:].count("style-heavy") > 70  # converged to the best strategy
    summary = bandit.summary()
    assert max(summary, key=lambda a: summary[a]["mean_reward"]) == "style-heavy"
    # state persists across restarts
    again = ThompsonBandit(state_path=tmp_path / "b.json")
    assert again.summary()["style-heavy"]["pulls"] == summary["style-heavy"]["pulls"]


def test_bandit_respects_candidate_cap():
    bandit = ThompsonBandit(max_candidates=1)
    assert all(s.n_candidates == 1 for s in bandit.strategies.values())
    assert len(bandit.strategies) == len(DEFAULT_STRATEGIES) - 1


def test_reward_model_prefers_clean_on_style_draft(profile):
    rm = RewardModel(HashingEmbedder())
    examples = ["Hi Sam,\n\nThanks for reaching out! Book a time here: {{calendly}}.\n\nBest regards,\nRishika"]
    good = finalize_reply("Hi Jane,\n\nThanks for reaching out! Book a time here: {{calendly}}.", profile, ["calendly"], "")
    bad = finalize_reply("Greetings. See https://fake.example.com for times. " * 5, profile, ["calendly"], "")
    sg, _ = rm.score(good, needed=["calendly"], example_replies=examples, sender_name="Jane")
    sb, parts = rm.score(bad, needed=["calendly"], example_replies=examples, sender_name="Jane")
    assert sg > sb
    assert parts["clean"] < 1 and parts["greeting"] < 1


async def test_best_of_n_picks_highest_reward(settings, llm):
    from app.main import build_pipeline

    settings.strategy = "best-of-3"
    pipe = build_pipeline(settings, llm)
    llm.responses = [
        json.dumps({"intents": ["schedule"], "artifacts": ["calendly"], "topic": "Scheduling"}),
        "see https://invented.example.com",
        "Hi Jane,\n\nHappy to chat! Grab any slot here: {{calendly}}.\n\nBest regards,\nRishika",
        "ok",
    ]
    resp = await pipe.generate(REQ)
    assert resp.candidates_considered == 3 and resp.strategy == "best-of-3"
    assert "invented" not in resp.draft_reply and "Happy to chat" in resp.draft_reply


async def test_feedback_updates_bandit_and_logs_preferences(settings, llm):
    from app.main import build_pipeline

    settings.strategy = ""  # let the bandit choose
    settings.preference_logging = True
    pipe = build_pipeline(settings, llm)
    resp = await pipe.generate(REQ)
    final = resp.draft_reply.replace("Hi", "Hey") + "\nP.S. Looking forward to it!"
    reward, arm = pipe.learn_from_feedback(FeedbackRequest(body=REQ.body, final_reply=final, draft_id=resp.draft_id))
    assert arm == resp.strategy and 0 < reward < 1
    assert pipe.bandit.summary()[arm]["pulls"] == 1
    pair = json.loads(pipe.preferences_path.read_text().splitlines()[0])
    assert pair["chosen"] == final.strip() and pair["rejected"] == resp.draft_reply
    # a draft can only be rewarded once
    assert pipe.learn_from_feedback(FeedbackRequest(body=REQ.body, final_reply=final, draft_id=resp.draft_id)) is None


def test_learning_endpoint(client):
    r = client.post("/api/generate-reply", json=REQ.model_dump()).json()
    fb = client.post("/api/feedback", json={"body": REQ.body, "final_reply": r["draft_reply"],
                                            "draft_id": r["draft_id"], "save_as_example": False}).json()
    assert fb["reward"] == 1.0 and fb["stored"] is False
    info = client.get("/api/learning").json()
    assert info["strategies"]["balanced"]["pulls"] == 1
    assert info["preference_pairs"] == 0  # unchanged drafts are not preference pairs


async def test_preference_logging_can_be_turned_off(settings, llm):
    from app.main import build_pipeline

    settings.strategy = ""
    settings.preference_logging = False
    pipe = build_pipeline(settings, llm)
    resp = await pipe.generate(REQ)
    assert pipe.learn_from_feedback(FeedbackRequest(body=REQ.body, final_reply="Totally rewritten by hand.",
                                                    draft_id=resp.draft_id)) is not None  # bandit still learns
    assert not pipe.preferences_path.exists()


async def test_minimize_prompts_strips_contact_details(settings, llm):
    from app.main import build_pipeline

    req = EmailRequest(subject="Call me", sender="Jane Doe <jane@acme.com>",
                       body="Ring +1 (212) 555-1234 or join https://secret.example/room, or mail jane@acme.com")
    settings.minimize_prompts = False
    await build_pipeline(settings, llm).generate(req)
    assert "555-1234" in str(llm.calls[-1])  # off by default: the model sees the email as-is

    settings.minimize_prompts = True
    await build_pipeline(settings, llm).generate(req)
    prompt = str(llm.calls[-1])
    assert all(s not in prompt for s in ("555-1234", "secret.example/room", "jane@acme.com"))
