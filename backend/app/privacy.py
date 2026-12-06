"""Best-effort data minimization, not anonymization or a sensitive-data detector."""
from __future__ import annotations

import re

from app.schemas import EmailRequest

_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_URL = re.compile(r"https?://[^\s<>]+")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d ().-]{7,}\d(?!\w)")
_SIGNATURE = re.compile(r"\n(?:-- ?\n|Sent from my (?:iPhone|Android).*)", re.I)


def minimize_text(text: str) -> str:
    text = _EMAIL.sub("[email removed]", text)
    text = _URL.sub("[link removed]", text)
    return _PHONE.sub("[number removed]", text)


def minimize_request(req: EmailRequest) -> EmailRequest:
    # Thread context is explicitly opt-in at the extension. Bound API callers too.
    def body(text: str, limit: int) -> str:
        return minimize_text(_SIGNATURE.split(text, maxsplit=1)[0])[:limit]

    return req.model_copy(update={
        "body": body(req.body, 6000),
        "subject": minimize_text(req.subject),
        "sender": minimize_text(req.sender),
        "instructions": minimize_text(req.instructions),
        "user_name": minimize_text(req.user_name) if req.user_name else None,
        "thread": [m.model_copy(update={"body": body(m.body, 1500), "sender": minimize_text(m.sender)})
                   for m in req.thread[-2:]],
    })
