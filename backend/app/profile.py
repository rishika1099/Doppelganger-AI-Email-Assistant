"""The user's profile: name, tone, signature, shareable artifacts and facts."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Artifact:
    key: str
    label: str
    value: str
    use_when: str = ""

    @property
    def enabled(self) -> bool:
        return bool(self.value.strip())


@dataclass
class Profile:
    name: str = "Rishika"
    full_name: str = ""
    signature: str = "Best,\nRishika"
    tone: str = "polite, proactive, and clear"
    artifacts: dict[str, Artifact] = field(default_factory=dict)
    facts: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> Profile:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        artifacts = {}
        for key, spec in (raw.get("artifacts") or {}).items():
            spec = spec or {}
            artifacts[key] = Artifact(
                key=key,
                label=str(spec.get("label") or key.replace("_", " ").title()),
                value=str(spec.get("value") or ""),
                use_when=str(spec.get("use_when") or ""),
            )
        name = str(raw.get("name") or "Rishika")
        return cls(
            name=name,
            full_name=str(raw.get("full_name") or name),
            signature=str(raw.get("signature") or f"Best regards,\n{name}").strip(),
            tone=str(raw.get("tone") or cls.tone),
            artifacts=artifacts,
            facts=[str(f) for f in (raw.get("facts") or [])],
        )

    @property
    def enabled_artifacts(self) -> dict[str, Artifact]:
        return {k: a for k, a in self.artifacts.items() if a.enabled}

    def public_view(self) -> dict:
        """Safe summary for the extension UI (labels only, values included since they are shareable)."""
        return {
            "name": self.name,
            "tone": self.tone,
            "artifacts": [
                {"key": a.key, "label": a.label, "enabled": a.enabled} for a in self.artifacts.values()
            ],
        }
