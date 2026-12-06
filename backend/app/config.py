"""Runtime settings, read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader so we do not need python-dotenv. Existing env vars win."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    # LLM
    llm_provider: str = "ollama"  # ollama | gemini | anthropic | openai | fake
    llm_model: str = ""  # empty -> provider default
    llm_base_url: str = ""  # empty -> provider default
    llm_api_key: str = ""
    llm_temperature: float = 0.4
    llm_timeout_s: float = 90.0
    llm_rate_limit_rpm: int = 0  # 0 = unlimited

    # Classification: "hybrid" (LLM + heuristics), "llm", or "heuristic" (no LLM call, fastest)
    classifier_mode: str = "hybrid"

    # Retrieval
    embedding_backend: str = "auto"  # auto | hashing | sentence-transformers
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k_examples: int = 4
    top_k_knowledge: int = 3
    graph_weight: float = 0.55  # weight of label-graph score vs semantic score when ranking examples

    # Generation
    max_reply_words: int = 160
    auto_send_threshold: float = 0.8

    # Learning (bandit over generation strategies + best-of-N reranking + preference logging)
    learning: bool = True
    strategy: str = ""  # pin one strategy by name (disables exploration), e.g. for evals
    max_candidates: int = 3  # cap on best-of-N; set 1 for slow local models

    # Paths
    data_dir: Path = field(default_factory=lambda: ROOT_DIR / "data")
    profile_path: Path = field(default_factory=lambda: ROOT_DIR / "config" / "profile.yaml")
    user_examples_path: Path = field(default_factory=lambda: ROOT_DIR / "data" / "user_examples.jsonl")

    @property
    def state_dir(self) -> Path:
        return self.user_examples_path.parent / "state"

    # Privacy: DPO preference pairs store full prompts (email text) on disk; minimizing strips
    # addresses, links and phone numbers before the model sees the email (useful with hosted models).
    preference_logging: bool = True
    minimize_prompts: bool = False

    # Server
    api_token: str = ""  # if set, requests must send X-API-Key
    cors_origins: tuple[str, ...] = ()
    cache_size: int = 128

    @classmethod
    def from_env(cls) -> Settings:
        _load_dotenv(ROOT_DIR / ".env")
        profile = _env("PROFILE_PATH", "")
        if not profile:
            default = ROOT_DIR / "config" / "profile.yaml"
            profile = str(default if default.exists() else ROOT_DIR / "config" / "profile.example.yaml")
        data_dir = Path(_env("DATA_DIR", str(ROOT_DIR / "data")))
        origins = tuple(o.strip() for o in _env("CORS_ORIGINS", "").split(",") if o.strip())
        return cls(
            preference_logging=_env("PREFERENCE_LOGGING", "true").lower() not in ("0", "false", "no"),
            minimize_prompts=_env("MINIMIZE_PROMPTS", "false").lower() in ("1", "true", "yes"),
            llm_provider=_env("LLM_PROVIDER", "ollama").lower(),
            llm_model=_env("LLM_MODEL", ""),
            llm_base_url=_env("LLM_BASE_URL", ""),
            llm_api_key=_env("LLM_API_KEY", "")
            or _env("GEMINI_API_KEY", "")
            or _env("ANTHROPIC_API_KEY", "")
            or _env("OPENAI_API_KEY", ""),
            llm_temperature=_env_float("LLM_TEMPERATURE", 0.4),
            llm_timeout_s=_env_float("LLM_TIMEOUT_S", 90.0),
            llm_rate_limit_rpm=_env_int("LLM_RATE_LIMIT_RPM", 0),
            classifier_mode=_env("CLASSIFIER_MODE", "hybrid").lower(),
            embedding_backend=_env("EMBEDDING_BACKEND", "auto").lower(),
            embedding_model=_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
            top_k_examples=_env_int("TOP_K_EXAMPLES", 4),
            top_k_knowledge=_env_int("TOP_K_KNOWLEDGE", 3),
            graph_weight=_env_float("GRAPH_WEIGHT", 0.55),
            max_reply_words=_env_int("MAX_REPLY_WORDS", 160),
            auto_send_threshold=_env_float("AUTO_SEND_THRESHOLD", 0.8),
            learning=_env("LEARNING", "true").lower() not in ("0", "false", "no"),
            strategy=_env("STRATEGY", ""),
            max_candidates=_env_int("MAX_CANDIDATES", 3),
            data_dir=data_dir,
            profile_path=Path(profile),
            user_examples_path=Path(_env("USER_EXAMPLES_PATH", str(data_dir / "user_examples.jsonl"))),
            api_token=_env("API_TOKEN", ""),
            cors_origins=origins,
            cache_size=_env_int("CACHE_SIZE", 128),
        )
