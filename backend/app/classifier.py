"""Hybrid intent/artifact classifier: LLM labels, cross-checked by keyword rules and nearest-neighbour votes."""
from __future__ import annotations

import logging
from collections import defaultdict

from app.llm import LLMProvider, extract_json
from app.profile import Profile
from app.prompts import CLASSIFY_SYSTEM, classify_prompt
from app.retrieval.graph import Example
from app.schemas import Classification
from app.taxonomy import (
    ARTIFACT_KEYS,
    COMPANIONS,
    INTENTS,
    RESUME_KEYS,
    keyword_artifacts,
    keyword_intents,
    normalize_labels,
)

logger = logging.getLogger(__name__)

KNN_VOTE_THRESHOLD = 0.45


def _knn_votes(neighbors: list[tuple[Example, float]], field: str) -> dict[str, float]:
    """Similarity-weighted share of neighbours carrying each label."""
    total = sum(max(s, 0.0) for _, s in neighbors) or 1.0
    votes: dict[str, float] = defaultdict(float)
    for ex, sim in neighbors:
        for label in getattr(ex, field):
            votes[label] += max(sim, 0.0) / total
    return dict(votes)


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def heuristic_labels(text: str, neighbors: list[tuple[Example, float]], profile: Profile):
    kw_i, kw_a = keyword_intents(text), keyword_artifacts(text)
    knn_i, knn_a = _knn_votes(neighbors, "intents"), _knn_votes(neighbors, "artifacts")

    intent_scores = {k: kw_i.get(k, 0) * 0.5 + knn_i.get(k, 0.0) for k in set(kw_i) | set(knn_i)}
    intents = [k for k, s in sorted(intent_scores.items(), key=lambda kv: -kv[1]) if s >= KNN_VOTE_THRESHOLD]
    # Artifacts need explicit textual evidence: a neighbour's resume link is not a reason to send one.
    artifacts = [k for k in kw_a if k in profile.artifacts or k in ARTIFACT_KEYS]
    artifacts.sort(key=lambda k: -(kw_a.get(k, 0) + knn_a.get(k, 0.0)))
    topic_votes: dict[str, float] = defaultdict(float)
    for ex, sim in neighbors:
        if ex.topic:
            topic_votes[ex.topic] += sim
    topic = max(topic_votes, key=topic_votes.get) if topic_votes else ""
    return intents or ["general_inquiry"], artifacts, topic


async def classify(
    text: str,
    neighbors: list[tuple[Example, float]],
    llm: LLMProvider,
    profile: Profile,
    mode: str = "hybrid",
) -> Classification:
    h_intents, h_artifacts, h_topic = heuristic_labels(text, neighbors, profile)
    if mode == "heuristic":
        return Classification(intents=h_intents, artifacts=with_companions(h_artifacts, profile, h_intents), topic=h_topic, method="heuristic")

    allowed_artifacts = list(profile.artifacts) or list(ARTIFACT_KEYS)
    try:
        raw = await llm.complete(CLASSIFY_SYSTEM, classify_prompt(text, profile), json_mode=True,
                                 temperature=0.0, max_tokens=200)
        data = extract_json(raw)
        intents = normalize_labels(data.get("intents"), INTENTS) or ["general_inquiry"]
        artifacts = normalize_labels(data.get("artifacts"), allowed_artifacts)
        topic = str(data.get("topic") or h_topic)[:60]
    except Exception as exc:  # noqa: BLE001 - fall back rather than fail the request
        logger.warning("LLM classification failed (%s); using heuristic labels", type(exc).__name__)
        return Classification(intents=h_intents, artifacts=with_companions(h_artifacts, profile, h_intents), topic=h_topic, method="heuristic-fallback",
                              agreement=0.5)

    agreement = 0.5 * _jaccard(intents, h_intents) + 0.5 * _jaccard(artifacts, h_artifacts)
    if mode == "hybrid":
        # Keyword artifact hits are high precision (e.g. the email literally says "Zoom"): add any the LLM missed.
        # A named meeting link ("zoom") beats the generic booking link when both match.
        for a in sorted(h_artifacts, key=lambda k: k == "calendly"):
            if a not in artifacts and keyword_artifacts(text).get(a, 0) >= 1 and not _conflicts(a, artifacts):
                artifacts.append(a)
    return Classification(intents=intents, artifacts=with_companions(artifacts, profile, intents), topic=topic,
                          method=mode,
                          agreement=round(agreement, 3))


def with_companions(artifacts: list[str], profile: Profile, intents: list[str] = ()) -> list[str]:
    """Add artifacts that belong together (GitHub and portfolio), when the profile has them.

    A request to meet always gets a way to book: the booking link, unless a meeting link is already there.
    """
    out = list(artifacts)
    has = lambda k: not profile.artifacts or k in profile.enabled_artifacts  # noqa: E731
    if ({"schedule", "reschedule"} & set(intents) and not {"calendly", "zoom_link"} & set(out)
            and has("calendly")):
        out.append("calendly")
    for a in artifacts:
        for c in COMPANIONS.get(a, ()):
            if c not in out and (not profile.artifacts or c in profile.enabled_artifacts):
                out.append(c)
    return out


def _conflicts(candidate: str, chosen: list[str]) -> bool:
    """Do not add a second resume, or a second meeting link, when one was already chosen."""
    for group in (set(RESUME_KEYS), {"calendly", "zoom_link"}):
        if candidate in group and group & set(chosen):
            return True
    return False
