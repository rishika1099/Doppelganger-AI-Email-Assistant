"""Intent / artifact taxonomy shared by the classifier, the graph and the evaluator."""
from __future__ import annotations

import re

INTENTS: dict[str, str] = {
    "schedule": "sender wants to set up a new meeting or call",
    "reschedule": "sender wants to move, postpone or cancel an existing meeting",
    "send_materials": "sender asks for documents, resume, links or other materials",
    "request_feedback": "sender asks you to review or give feedback on something",
    "share_feedback": "sender gives you feedback or a review of your work",
    "request_info": "sender asks a question or wants information/contact details",
    "confirm": "sender asks you to confirm attendance, receipt, or details",
    "accept_or_decline": "sender extends an offer/invitation needing a yes or no",
    "follow_up": "sender is checking in on a previous thread",
    "general_inquiry": "anything else",
}

ARTIFACT_KEYS: tuple[str, ...] = (
    "calendly",
    "zoom_link",
    "ds_resume",
    "swe_resume",
    "mle_resume",
    "fde_resume",
    "ai_resume",
    "aipm_resume",
    "linkedin_profile",
    "github",
    "portfolio",
    "substack",
    "email_address",
    "phone_number",
    "draft",
    "report",
)

# Resume variants, most specific role first: when an email matches several, keep the first.
RESUME_KEYS: tuple[str, ...] = ("aipm_resume", "fde_resume", "mle_resume", "ai_resume", "ds_resume", "swe_resume")

# Artifacts that always travel together: code samples get both GitHub and the portfolio.
COMPANIONS: dict[str, tuple[str, ...]] = {"github": ("portfolio",), "portfolio": ("github",)}

# Labels that can stand in for each other (e.g. a Calendly link answers a "send me a zoom" ask).
EQUIVALENT: dict[str, set[str]] = {
    "zoom_link": {"calendly"},
    "calendly": {"zoom_link"},
    "report": {"draft"},
    "draft": {"report"},
    "reschedule": {"schedule"},
    "schedule": {"reschedule"},
}

# High-precision keyword rules used by the heuristic classifier and as a cross-check on the LLM.
_INTENT_RULES: dict[str, list[str]] = {
    "reschedule": [r"\breschedul", r"\bpostpone", r"\bmove (our|the) (meeting|call)", r"\bpush (it|the meeting) back",
                   r"\bconflict\b", r"\bcan(no|')t make it", r"\bdifferent time", r"\bcancel"],
    "schedule": [r"\bschedul", r"\bmeet(ing)?\b", r"\bset up a (call|time)", r"\bavailab", r"\bbook a",
                 r"\bfind a time", r"\bcatch up", r"\b(quick|short)( zoom| video| phone)? call", r"\bwhat time works",
                 r"\btime (for|to) (a |chat|talk|connect)", r"\bwhen (are|would) you (be )?free"],
    "send_materials": [r"\bsend (me|over|us)", r"\bshare (your|the)", r"\bresume\b", r"\bcv\b", r"\bportfolio",
                       r"\battach", r"\bwork samples?"],
    "request_feedback": [r"\bfeedback on", r"\breview (my|the|our)", r"\bthoughts on", r"\btake a look",
                         r"\bcomments on", r"\bcould you review"],
    "share_feedback": [r"\bi (really )?(liked|enjoyed|loved)", r"\bgreat (job|work)", r"\bmy feedback",
                       r"\bhere (is|are) (my|some) (feedback|comments|notes)"],
    "request_info": [r"\bcould you (tell|let me know)", r"\bwhat is your", r"\bphone number", r"\blinkedin",
                     r"\bgithub", r"\bcontact", r"\bdo you have", r"\bcan you provide"],
    "confirm": [r"\bconfirm", r"\bstill on\b", r"\bplease acknowledge", r"\bare we (still )?good"],
    "accept_or_decline": [r"\binvit", r"\boffer\b", r"\bwould you (like|be interested)", r"\bjoin (us|our)",
                          r"\bopportunity"],
    "follow_up": [r"\bfollow(ing)? up", r"\bcheck(ing)? in", r"\bany update", r"\bjust wanted to circle back"],
}

_ARTIFACT_RULES: dict[str, list[str]] = {
    "calendly": [r"\bcalendly", r"\bbook a (time|slot)", r"\byour availability", r"\bschedul",
                 r"\bare you (free|available)", r"\b(intro|introductory|quick|short|brief|first) (call|chat)",
                 r"\bfind a time", r"\btime to (talk|chat|connect|meet)", r"\bhop on a call"],
    "zoom_link": [r"\bzoom", r"\bvideo call", r"\bvirtual(ly)? meet", r"\bmeeting link", r"\bonline meeting"],
    "ds_resume": [r"\b(data scien|machine learning|\bml\b|analytics|data analyst|ai/ml)"],
    "swe_resume": [r"\b(software engineer|swe\b|backend|frontend|full[- ]stack|developer role)"],
    "mle_resume": [r"\b(machine learning engineer|ml engineer|mle\b|ml infra|mlops|ml platform)"],
    "fde_resume": [r"\b(forward[- ]deployed|fde\b|solutions engineer|customer engineer|deployment engineer)"],
    "aipm_resume": [r"\b(product manager|product management|\bapm\b|\bpm (role|position|internship))"],
    "ai_resume": [r"\b(ai engineer|llm engineer|applied ai|gen(erative)? ?ai|ai product engineer)"],
    "linkedin_profile": [r"\blinkedin", r"\bprofessional profile", r"\bconnect (with you|on)"],
    "github": [r"\bgithub", r"\bcode samples?", r"\brepositor"],
    "portfolio": [r"\bportfolio", r"\bwork samples?", r"\bpersonal (site|website)"],
    "substack": [r"\bsubstack", r"\bnewsletter", r"\byour (blog|writing|posts)"],
    "email_address": [r"\b(personal|school|work|best|preferred|right) email( address)?\b", r"\bemail address"],
    "phone_number": [r"\bphone", r"\bcall you\b", r"\byour number", r"\btext you"],
    "draft": [r"\bdraft", r"\bmanuscript", r"\bproposal"],
    "report": [r"\breport\b", r"\bprogress update", r"\bstatus update", r"\bsummary of"],
}

_COMPILED_INTENTS = {k: [re.compile(p, re.I) for p in v] for k, v in _INTENT_RULES.items()}
_COMPILED_ARTIFACTS = {k: [re.compile(p, re.I) for p in v] for k, v in _ARTIFACT_RULES.items()}
_RESUME = re.compile(r"\b(resume|cv|résumé)\b", re.I)


def keyword_intents(text: str) -> dict[str, int]:
    """Return intent -> number of matching rules."""
    hits = {k: sum(1 for p in pats if p.search(text)) for k, pats in _COMPILED_INTENTS.items()}
    hits = {k: v for k, v in hits.items() if v}
    # "reschedule" phrasing also trips the generic "meeting" rule; prefer the specific label.
    if "reschedule" in hits and hits.get("schedule", 0) <= hits["reschedule"]:
        hits.pop("schedule", None)
    return hits


def keyword_artifacts(text: str) -> dict[str, int]:
    hits = {k: sum(1 for p in pats if p.search(text)) for k, pats in _COMPILED_ARTIFACTS.items()}
    # Domain words alone do not mean "send a resume": require an explicit resume/CV mention.
    resumes = [k for k in RESUME_KEYS if hits.get(k)]
    if not _RESUME.search(text):
        for k in resumes:
            hits.pop(k)
    else:
        for k in resumes[1:]:
            hits.pop(k)
    return {k: v for k, v in hits.items() if v}


def normalize_labels(labels, allowed) -> list[str]:
    """Lower-case, de-duplicate and drop labels that are not in the allowed set."""
    out: list[str] = []
    allowed_set = set(allowed)
    for raw in labels or []:
        if not isinstance(raw, str):
            continue
        label = raw.strip().lower().replace(" ", "_").replace("-", "_")
        if label in allowed_set and label not in out:
            out.append(label)
    return out
