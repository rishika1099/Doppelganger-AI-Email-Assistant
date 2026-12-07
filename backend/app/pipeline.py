"""End-to-end reply pipeline: retrieve -> classify -> graph re-rank -> generate -> guard -> score."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from collections import OrderedDict

from app.classifier import classify
from app.config import Settings
from app.guard import GuardResult, finalize_reply
from app.learning import RewardModel, Strategy, ThompsonBandit, edit_reward
from app.llm import LLMError, LLMProvider
from app.profile import Profile
from app.prompts import reply_prompt, reply_system
from app.retrieval.graph import Example
from app.retrieval.knowledge_base import KnowledgeBase
from app.schemas import (
    EmailRequest,
    ExampleSource,
    FeedbackRequest,
    KnowledgeSource,
    ReplyResponse,
    Sources,
)

logger = logging.getLogger(__name__)

_QUOTED = re.compile(r"\n(On .{5,200}wrote:|-{2,} ?Original Message ?-{2,}|From: .+\nSent: ).*", re.S | re.I)
_TITLES = {"prof": "Professor", "professor": "Professor", "dr": "Dr.", "mr": "Mr.", "ms": "Ms.", "mrs": "Mrs."}
_NAME_FROM_EMAIL = re.compile(r"^([A-Za-z]+)[._-]?([A-Za-z]*)@")


def clean_email_text(text: str) -> str:
    """Drop quoted history and collapse whitespace so retrieval sees only the new message."""
    text = _QUOTED.sub("", text.replace("\r\n", "\n"))
    text = "\n".join(line for line in text.split("\n") if not line.lstrip().startswith(">"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def sender_first_name(sender: str) -> str:
    """'Jane Doe <jane@x.com>' -> 'Jane'; 'jane.doe@x.com' -> 'Jane'; generic inboxes -> ''."""
    sender = sender.strip()
    m = re.match(r'^"?([^"<@]+?)"?\s*<', sender)
    if m:
        parts = [p.strip(",") for p in m.group(1).split()]
        if ", " in m.group(1) and len(parts) >= 2:  # "Doe, Jane"
            parts = parts[1:] + parts[:1]
        title = parts[0].rstrip(".").lower()
        if title in _TITLES and len(parts) > 1:
            return f"{_TITLES[title]} {parts[-1].title()}"
        return parts[0].title()
    m = _NAME_FROM_EMAIL.match(sender)
    if m and m.group(1).lower() not in {"info", "noreply", "no", "hello", "contact", "team", "support", "admin",
                                        "hr", "jobs", "careers", "recruiting", "office"}:
        return m.group(1).title() if len(m.group(1)) > 2 else ""
    return ""


class ReplyPipeline:
    def __init__(self, settings: Settings, profile: Profile, kb: KnowledgeBase, llm: LLMProvider):
        self.settings = settings
        self.profile = profile
        self.kb = kb
        self.llm = llm
        self._cache: OrderedDict[str, ReplyResponse] = OrderedDict()
        self.bandit = ThompsonBandit(state_path=settings.state_dir / "bandit.json",
                                     max_candidates=max(1, settings.max_candidates))
        self.reward_model = RewardModel(kb.embedder)
        self.preferences_path = settings.state_dir / "preferences.jsonl"
        # draft_id -> what we need to learn from feedback on that draft
        self._pending: OrderedDict[str, dict] = OrderedDict()

    def _pick_strategy(self, topic: str) -> Strategy:
        s = self.settings
        if s.strategy and s.strategy in self.bandit.strategies:
            return self.bandit.strategies[s.strategy]
        if not s.learning:
            return Strategy("static", s.top_k_examples, s.llm_temperature, s.graph_weight, 1)
        return self.bandit.select(topic)

    def _cache_key(self, req: EmailRequest) -> str:
        return hashlib.sha256(json.dumps(req.model_dump(), sort_keys=True).encode()).hexdigest()

    async def generate(self, req: EmailRequest, *, use_cache: bool = True) -> ReplyResponse:
        key = self._cache_key(req)
        if use_cache and key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key].model_copy(update={"cached": True, "latency_ms": 0})

        t0 = time.perf_counter()
        s = self.settings
        body = clean_email_text(req.body)
        if self.settings.minimize_prompts:
            from app.privacy import minimize_request

            req = minimize_request(req)
            body = clean_email_text(req.body)
        query = f"{req.subject}\n{body}".strip()

        # 1. Semantic neighbours (also used as kNN votes by the classifier)
        neighbors = self.kb.search_examples(query, k=max(8, s.top_k_examples * 2))
        neighbor_pairs = [(ex, hit.dense) for ex, hit in neighbors]

        # 2. Intents / artifacts
        labels = await classify(query, neighbor_pairs[:5], self.llm, self.profile, s.classifier_mode)
        strategy = self._pick_strategy(labels.topic)

        # 3. Graph re-rank: fuse label overlap with semantic similarity over the graph's candidate set
        dense = self.kb.dense_example_scores(query)
        candidate_ids = self.kb.graph.candidates(labels.intents, labels.artifacts) | {ex.id for ex, _ in neighbors}
        index_of = {ex.id: i for i, ex in enumerate(self.kb.examples)}
        ranked: list[tuple[float, Example, float]] = []
        for cid in candidate_ids:
            ex = self.kb.by_id[cid]
            sem = float(max(dense[index_of[cid]], 0.0))
            g = self.kb.graph.score(cid, labels.intents, labels.artifacts, labels.topic)
            boost = 0.05 if ex.source == "user" else 0.0  # the user's own sent replies are the best style signal
            ranked.append((strategy.graph_weight * g + (1 - strategy.graph_weight) * sem + boost, ex, sem))
        ranked.sort(key=lambda r: -r[0])
        top = ranked[: strategy.top_k]
        examples = [ex for _, ex, _ in top]

        # 4. Knowledge snippets
        knowledge_hits = self.kb.search_knowledge(query, s.top_k_knowledge)
        knowledge = [text for text, _ in knowledge_hits]

        # 5. Generate
        thread_text = "\n---\n".join(
            f"From: {m.sender}\n{clean_email_text(m.body)[:1500]}" for m in req.thread[-4:]
        )
        prompt = reply_prompt(
            profile=self.profile,
            subject=req.subject,
            sender_name=sender_first_name(req.sender),
            email_text=body[:6000],
            thread_text=thread_text,
            intents=labels.intents,
            artifacts=labels.artifacts,
            examples=examples,
            knowledge=knowledge,
            tone=req.tone,
            instructions=req.instructions,
        )
        system = reply_system(self.profile, s.max_reply_words)
        if req.user_name and req.user_name != self.profile.name:
            system += f"\nThe reply is from {req.user_name}."
        n = max(1, min(strategy.n_candidates, s.max_candidates))
        if s.minimize_prompts:
            from app.privacy import minimize_text

            system, prompt = minimize_text(system), minimize_text(prompt)
        raw = await asyncio.gather(
            *[self.llm.complete(system, prompt, temperature=strategy.temperature, max_tokens=700) for _ in range(n)],
            return_exceptions=True,
        )
        drafts = [d for d in raw if isinstance(d, str) and d.strip()]
        if not drafts:
            err = next((d for d in raw if isinstance(d, Exception)), None)
            raise err if isinstance(err, LLMError) else LLMError(f"The model returned no usable reply ({err})")

        # 6. Guard every candidate, then best-of-N rerank with the reward model
        source_text = req.body + "\n" + "\n".join(m.body for m in req.thread)
        needed = [a for a in labels.artifacts if a in self.profile.enabled_artifacts]
        scored: list[tuple[float, GuardResult]] = []
        for d in drafts:
            g = finalize_reply(d, self.profile, labels.artifacts, source_text)
            r, _ = self.reward_model.score(g, needed=needed, example_replies=[ex.reply for ex in examples],
                                           sender_name=sender_first_name(req.sender))
            scored.append((r, g))
        reward, guarded = max(scored, key=lambda x: x[0])

        retrieval = top[0][0] if top else 0.0
        coverage = (sum(a in guarded.used_artifacts for a in needed) / len(needed)) if needed else 1.0
        knowledge_sim = max((h.dense for _, h in knowledge_hits), default=0.0)
        penalty = min(0.3, 0.1 * sum("invented" in w for w in guarded.warnings))
        breakdown = {
            "retrieval": round(min(retrieval, 1.0), 3),
            "label_agreement": round(labels.agreement, 3),
            "artifact_coverage": round(coverage, 3),
            "knowledge": round(max(knowledge_sim, 0.0), 3),
            "penalty": round(penalty, 3),
        }
        confidence = (0.4 * breakdown["retrieval"] + 0.3 * breakdown["label_agreement"]
                      + 0.2 * breakdown["artifact_coverage"] + 0.1 * breakdown["knowledge"] - penalty)
        confidence = round(max(0.0, min(1.0, confidence)), 3)

        resp = ReplyResponse(
            draft_reply=guarded.text,
            attachments=[k for k in guarded.used_artifacts
                         if k in self.profile.artifacts and self.profile.artifacts[k].attachable],
            intents=labels.intents,
            artifacts=labels.artifacts,
            topic=labels.topic,
            confidence=confidence,
            confidence_breakdown=breakdown,
            auto_send=confidence >= s.auto_send_threshold and not guarded.warnings,
            sources=Sources(
                examples=[
                    ExampleSource(id=ex.id, subject=ex.subject, score=round(score, 3), intents=ex.intents,
                                  artifacts=ex.artifacts, preview=ex.reply[:220])
                    for score, ex, _ in top
                ],
                knowledge=[KnowledgeSource(text=t, score=round(h.score, 3)) for t, h in knowledge_hits],
            ),
            warnings=guarded.warnings,
            provider=self.llm.name,
            model=self.llm.model,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            draft_id=uuid.uuid4().hex,
            strategy=strategy.name,
            reward=reward,
            candidates_considered=len(scored),
        )
        self._pending[resp.draft_id] = {"strategy": strategy.name, "topic": labels.topic, "draft": guarded.text,
                                        "system": system if s.preference_logging else "",
                                        "prompt": prompt if s.preference_logging else ""}
        if len(self._pending) > 500:
            self._pending.popitem(last=False)
        self._cache[key] = resp
        if len(self._cache) > s.cache_size:
            self._cache.popitem(last=False)
        return resp

    def learn_from_feedback(self, fb: FeedbackRequest) -> tuple[float, str] | None:
        """Online RL update: reward the strategy that produced the draft, log a DPO preference pair."""
        if not self.settings.learning:
            return None
        pending = self._pending.pop(fb.draft_id, None) if fb.draft_id else None
        if not pending:
            return None
        reward = round(edit_reward(pending["draft"], fb.final_reply), 4)
        self.bandit.update(pending["strategy"], reward, pending["topic"])
        if self.settings.preference_logging and reward < 0.98:  # the user changed something: (prompt, chosen=final, rejected=draft)
            self.preferences_path.parent.mkdir(parents=True, exist_ok=True)
            with self.preferences_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"system": pending["system"], "prompt": pending["prompt"],
                                    "chosen": fb.final_reply.strip(), "rejected": pending["draft"],
                                    "reward": reward, "strategy": pending["strategy"]}, ensure_ascii=False) + "\n")
        logger.info("Feedback: strategy=%s reward=%.3f", pending["strategy"], reward)
        return reward, pending["strategy"]

    def preference_count(self) -> int:
        if not self.preferences_path.is_file():
            return 0
        with self.preferences_path.open(encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def add_feedback(self, fb: FeedbackRequest) -> Example:
        ex = Example(
            id=f"user-{uuid.uuid4().hex[:12]}",
            subject=fb.subject,
            sender=fb.sender,
            body=clean_email_text(fb.body),
            reply=self._templatize(fb.final_reply),
            intents=fb.intents,
            artifacts=fb.artifacts,
            topic=fb.topic,
            source="user",
        )
        self.kb.add_user_example(ex)
        self._cache.clear()
        return ex

    def _templatize(self, reply: str) -> str:
        """Store artifact values as placeholders so a changed link in the profile propagates."""
        for key, art in self.profile.enabled_artifacts.items():
            reply = reply.replace(art.value, "{{" + key + "}}")
        return reply.strip()
