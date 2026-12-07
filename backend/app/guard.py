"""Post-processing that makes drafts safe to insert: real links only, clean formatting, right sign-off."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.profile import Profile

PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}|\[\[\s*([a-zA-Z0-9_]+)\s*\]\]")
URL = re.compile(r"https?://[^\s<>()\"']+[^\s<>()\"'.,;:!?]")
PHONE = re.compile(r"(?<![\w/])\+?\d[\d\s().-]{8,}\d(?![\w/])")
PREAMBLE = re.compile(
    r"^\s*(here(?:'s| is) (?:a |the |my )?(?:draft|reply|response)[^\n]*:|sure[,!][^\n]*:|subject:[^\n]*)\s*\n+",
    re.I,
)


@dataclass
class GuardResult:
    text: str
    used_artifacts: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _norm_url(u: str) -> str:
    return u.rstrip("/").lower()


def finalize_reply(draft: str, profile: Profile, required_artifacts: list[str], source_text: str) -> GuardResult:
    """Resolve placeholders, remove links that did not come from the profile or the email, ensure sign-off.

    Args:
        draft: raw LLM output
        profile: the user profile holding artifact values
        required_artifacts: artifacts the classifier says the reply needs
        source_text: incoming email + thread; links quoted from there are allowed
    """
    warnings: list[str] = []
    used: list[str] = []
    # Small models sometimes copy the <reply> tags used around the few-shot examples.
    text = re.sub(r"</?\s*(?:reply|incoming|example)\s*>", "", draft, flags=re.I)
    text = PREAMBLE.sub("", text.strip())
    text = text.strip().strip('"').strip()
    enabled = profile.enabled_artifacts

    def _resolve(m: re.Match) -> str:
        key = (m.group(1) or m.group(2)).lower()
        art = enabled.get(key)
        if art is None:
            warnings.append(f"Removed placeholder for unavailable artifact '{key}'")
            return ""
        if key not in used:
            used.append(key)
        return art.value

    text = PLACEHOLDER.sub(_resolve, text)

    allowed_urls = {_norm_url(a.value) for a in enabled.values() if URL.match(a.value)}
    allowed_urls |= {_norm_url(u) for u in URL.findall(source_text)}
    allowed_values = " ".join(a.value for a in enabled.values()) + " " + source_text

    def _check_url(m: re.Match) -> str:
        if _norm_url(m.group(0)) in allowed_urls:
            return m.group(0)
        warnings.append(f"Removed a link the model invented: {m.group(0)[:80]}")
        return "[link]"

    text = URL.sub(_check_url, text)

    def _check_phone(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        if len(digits) < 9 or digits in re.sub(r"\D", "", allowed_values):
            return m.group(0)
        warnings.append("Removed a phone number the model invented")
        return "[phone]"

    text = PHONE.sub(_check_phone, text)

    # Anything required that the model forgot: add it right before the sign-off.
    missing = [a for a in required_artifacts if a in enabled and a not in used and enabled[a].value not in text]
    for key, art in enabled.items():
        if key not in used and art.value in text:
            used.append(key)
    body, signoff = _split_signoff(text, profile)
    if missing:
        lines = "\n".join(f"{enabled[a].label}: {enabled[a].value}" for a in missing)
        body = f"{body.rstrip()}\n\n{lines}"
        used.extend(missing)
        warnings.append(f"Added missing artifact(s): {', '.join(missing)}")
    for a in required_artifacts:
        if a not in enabled:
            warnings.append(f"'{a}' looks needed but has no value in your profile")

    text = f"{body.rstrip()}\n\n{signoff or profile.signature}"
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    return GuardResult(text=text.strip(), used_artifacts=used, warnings=list(dict.fromkeys(warnings)))


_SIGNOFF = re.compile(
    r"(?:\n\s*|\s+)(?i:best(?: regards| wishes)?|kind regards|warm regards|regards|thanks(?: again)?|"
    r"thank you|cheers|sincerely|all the best)"
    r"(?:\s*[,!.]?[ \t]*\n\s*[A-Z][\w.\- ]{0,40}|\s*[,!.]\s*[A-Z][\w.\- ]{0,40}|\s*[,!.]?)\s*$"
)


def _own_closing(text: str, profile: Profile) -> re.Match | None:
    """A closing the model wrote itself, e.g. "Looking forward to it,\\nRishika"."""
    names = "|".join(re.escape(n) for n in {profile.name, profile.full_name} if n)
    if not names:
        return None
    return re.search(rf"\n[ \t]*([^\n]{{1,40}}[,!])[ \t]*\n[ \t]*(?:{names})[^\n]{{0,40}}(?:\n[^\n]{{0,120}}){{0,2}}$", text.rstrip())


def _split_signoff(text: str, profile: Profile) -> tuple[str, str]:
    """Split off the closing ("Best,\\nRishika") and replace it with the profile signature.

    If the model also wrote its own named closing just before it, keep that one and drop the
    duplicate, so a reply never signs off twice.
    """
    body, signoff = text, profile.signature
    if body.rstrip().endswith(profile.signature.strip()):
        body = body.rstrip()[: -len(profile.signature.strip())]
    else:
        m = _SIGNOFF.search(body)
        if m and len(body) - m.start() < 80:
            body = body[: m.start()]
    own = _own_closing(body, profile)
    if own:
        # Keep the model's own closing line, then the rest of the signature (name, links).
        sig_lines = profile.signature.strip().split("\n")
        rest = "\n".join(sig_lines[1:]) if len(sig_lines) > 1 else profile.name
        body, signoff = body[: own.start()], f"{own.group(1).strip()}\n{rest}"
    return body, signoff
