"""Build data/examples.json, data/benchmark.json and data/knowledge.csv from the synthetic persona files.

Run from the repo root:  python scripts/build_dataset.py
IDs are deterministic (uuid5 of subject + sender), so rebuilding gives the same files.
"""
from __future__ import annotations

import csv
import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dataset_benchmark import BENCHMARK  # noqa: E402
from dataset_examples_a import EXAMPLES_A  # noqa: E402
from dataset_examples_b import EXAMPLES_B  # noqa: E402

DATA = HERE.parent / "data"
NS = uuid.UUID("6f1c1d2e-0b7a-4c1e-9a55-3d0e5c2b7f10")
FIELDS = ("topic", "intents", "artifacts", "subject", "sender", "body", "reply")

KNOWLEDGE = [
    ("How can I schedule a meeting with Rishika?", "Please use my Calendly link {{calendly}} to book a time that works for you."),
    ("What are Rishika's preferred meeting times?", "Rishika prefers Wednesday or Thursday between 10 AM and 2 PM Eastern Time. You can see open slots here: {{calendly}}"),
    ("What is Rishika's Calendly link?", "{{calendly}}"),
    ("Can I see Rishika's data science resume?", "Yes, here is Rishika's data science and ML resume: {{ds_resume}}"),
    ("Can I see Rishika's software engineering resume?", "Yes, here is Rishika's software engineering resume: {{swe_resume}}"),
    ("What is Rishika's LinkedIn?", "{{linkedin_profile}}"),
    ("Where is Rishika's code?", "Rishika's projects and code are on GitHub: {{github}}"),
    ("Does Rishika have a portfolio?", "Yes, project write-ups are on her portfolio: {{portfolio}}"),
    ("What is Rishika's phone number?", "{{phone_number}}"),
    ("Can we meet on Zoom?", "Yes, here is Rishika's Zoom link: {{zoom_link}}"),
    ("What does Rishika work on?", "Rishika is a graduate student working on LLM evaluation, red-teaming and AI safety, with experience in both data science and software engineering."),
    ("What roles is Rishika interested in?", "Applied ML, LLM evaluation and research engineering roles, as well as data science roles."),
    ("What tools does Rishika use?", "Python, PyTorch, FastAPI, SQL and Hugging Face, plus cloud tools on GCP."),
    ("Is Rishika a teaching assistant?", "Yes, Rishika is a TA for a graduate NLP course and runs weekly recitations and office hours."),
    ("When are Rishika's office hours?", "Office hours are weekly. Students who can't make them can book a slot here: {{calendly}}"),
    ("How fast does Rishika reply to email?", "Usually within one business day."),
    ("Does Rishika accept extension requests from students?", "Extensions go through the instructor. Students should email the professor and cc Rishika."),
    ("Where should regrade requests go?", "Students should email Rishika with the question number and a short explanation, and she reviews it against the rubric within a week."),
    ("Is Rishika open to research collaborations?", "Yes, especially on LLM evaluation, jailbreak and red-teaming benchmarks."),
    ("Can Rishika review a paper or draft?", "Yes, usually within a week. Send the draft and say which sections need the most attention."),
    ("Does Rishika do coffee chats or informational interviews?", "Yes, happy to chat with students and alums. Book a time here: {{calendly}}"),
    ("Is Rishika willing to relocate?", "Rishika prefers roles in New York and is open to hybrid work."),
    ("How should recruiters share job details?", "Send the job description and team, and Rishika will reply with the right resume."),
    ("Does Rishika give talks or mentor?", "Yes, she speaks on student panels and mentors students interested in AI."),
]


def _record(ex: dict, ex_id: str) -> dict:
    missing = [f for f in FIELDS if f not in ex]
    if missing:
        raise ValueError(f"{ex.get('subject')!r} is missing {missing}")
    return {"id": ex_id, **{f: ex[f] for f in FIELDS}}


def main() -> None:
    examples = EXAMPLES_A + EXAMPLES_B
    keys = [(e["subject"], e["sender"]) for e in examples + BENCHMARK]
    if len(keys) != len(set(keys)):
        raise SystemExit("Duplicate subject + sender pair found")
    out = [_record(e, str(uuid.uuid5(NS, e["subject"] + "|" + e["sender"]))) for e in examples]
    bench = [_record(e, f"benchmark_{i:03d}") for i, e in enumerate(BENCHMARK, 1)]

    DATA.mkdir(exist_ok=True)
    (DATA / "examples.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    (DATA / "benchmark.json").write_text(json.dumps(bench, indent=2, ensure_ascii=False) + "\n")
    with (DATA / "knowledge.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["question", "answer"])
        w.writerows(KNOWLEDGE)
    print(f"examples: {len(out)}  benchmark: {len(bench)}  knowledge: {len(KNOWLEDGE)}")


if __name__ == "__main__":
    main()
