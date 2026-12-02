"""Evaluate the reply pipeline on the held-out benchmark.

    python -m eval.run_eval                        # uses LLM_PROVIDER from .env / environment
    python -m eval.run_eval --provider fake        # offline smoke run (no model needed)
    python -m eval.run_eval --provider ollama --model llama3.1 --judge

Writes eval/results/<provider>-<model>.json and .md.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import Settings  # noqa: E402
from app.guard import PLACEHOLDER  # noqa: E402
from app.llm import extract_json  # noqa: E402
from app.main import build_pipeline  # noqa: E402
from app.schemas import EmailRequest  # noqa: E402

from eval.metrics import label_prf, percentile, rouge_1, rouge_l  # noqa: E402

JUDGE_SYSTEM = "You grade email replies. Answer with one JSON object only."
JUDGE_PROMPT = """Grade the candidate reply to the incoming email from 1 (poor) to 5 (excellent) on:
relevance (answers what was asked), completeness (shares everything needed), tone (professional, warm),
and style_match (similar in structure and voice to the reference reply).

<incoming>{email}</incoming>
<reference>{reference}</reference>
<candidate>{candidate}</candidate>

Return JSON: {{"relevance": n, "completeness": n, "tone": n, "style_match": n}}"""


async def run(args) -> dict:
    settings = Settings.from_env()
    if args.provider:
        settings.llm_provider = args.provider
    if args.model:
        settings.llm_model = args.model
    if args.classifier:
        settings.classifier_mode = args.classifier
    settings.strategy = args.strategy  # pin a strategy so runs are comparable
    settings.user_examples_path = ROOT / "eval" / ".no_user_examples.jsonl"  # keep the benchmark clean
    pipe = build_pipeline(settings)
    profile = pipe.profile
    bench = json.loads((ROOT / "data" / "benchmark.json").read_text())[: args.limit or None]

    rows = []
    for i, item in enumerate(bench, 1):
        req = EmailRequest(subject=item["subject"], sender=item["sender"], body=item["body"])
        t0 = time.perf_counter()
        try:
            resp = await pipe.generate(req, use_cache=False)
        except Exception as exc:  # noqa: BLE001
            print(f"[{i}/{len(bench)}] {item['id']}: FAILED {exc}")
            rows.append({"id": item["id"], "error": str(exc)})
            continue
        latency = time.perf_counter() - t0
        reference = PLACEHOLDER.sub(lambda m: profile.artifacts.get(m.group(1) or m.group(2)).value
                                    if profile.artifacts.get(m.group(1) or m.group(2)) else "", item["reply"])
        needed = [a for a in item["artifacts"] if a in profile.enabled_artifacts]
        delivered = sum(profile.artifacts[a].value in resp.draft_reply for a in needed)
        row = {
            "id": item["id"],
            "intent": label_prf(resp.intents, item["intents"]),
            "artifact": label_prf(resp.artifacts, item["artifacts"]),
            "rougeL": rouge_l(resp.draft_reply, reference),
            "rouge1": rouge_1(resp.draft_reply, reference),
            "link_delivery": delivered / len(needed) if needed else 1.0,
            "hallucinated_links": sum("invented" in w for w in resp.warnings),
            "confidence": resp.confidence,
            "latency_s": latency,
            "pred": {"intents": resp.intents, "artifacts": resp.artifacts},
            "gold": {"intents": item["intents"], "artifacts": item["artifacts"]},
            "draft": resp.draft_reply,
        }
        if args.judge:
            try:
                raw = await pipe.llm.complete(JUDGE_SYSTEM, JUDGE_PROMPT.format(
                    email=item["body"], reference=reference, candidate=resp.draft_reply), json_mode=True,
                    temperature=0.0, max_tokens=120)
                scores = {k: float(v) for k, v in extract_json(raw).items() if isinstance(v, (int, float))}
                row["judge"] = scores
            except Exception as exc:  # noqa: BLE001
                print(f"  judge failed: {exc}")
        rows.append(row)
        print(f"[{i}/{len(bench)}] {item['id']}: intent F1={row['intent']['f1']:.2f} "
              f"artifact F1={row['artifact']['f1']:.2f} ROUGE-L={row['rougeL']:.2f} {latency:.1f}s")

    ok = [r for r in rows if "error" not in r]
    agg = {"n": len(bench), "failed": len(bench) - len(ok), "provider": pipe.llm.name, "model": pipe.llm.model,
           "classifier": settings.classifier_mode, "strategy": settings.strategy, "embedder": pipe.kb.embedder.name}
    if ok:
        for key in ("intent", "artifact"):
            for m in ("precision", "recall", "f1", "exact"):
                agg[f"{key}_{m}"] = mean(r[key][m] for r in ok)
        for key in ("rougeL", "rouge1", "link_delivery", "confidence"):
            agg[key] = mean(r[key] for r in ok)
        agg["hallucinated_link_rate"] = float(mean(r["hallucinated_links"] > 0 for r in ok))
        lat = [r["latency_s"] for r in ok]
        agg["latency_p50_s"], agg["latency_p95_s"] = percentile(lat, 0.5), percentile(lat, 0.95)
        judged = [r["judge"] for r in ok if r.get("judge")]
        if judged:
            for k in judged[0]:
                agg[f"judge_{k}"] = mean(j.get(k, 0) for j in judged)
    return {"aggregate": agg, "rows": rows}


def write_report(result: dict, out_dir: Path) -> Path:
    agg = result["aggregate"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{agg['provider']}-{agg['model']}-{agg['strategy']}".replace("/", "_").replace(":", "_")
    (out_dir / f"{stem}.json").write_text(json.dumps(result, indent=2))
    lines = [f"# Eval: {agg['provider']} / {agg['model']}", "",
             f"Benchmark: {agg['n']} emails, strategy `{agg['strategy']}`, classifier `{agg['classifier']}`, embedder `{agg['embedder']}`", "",
             "| Metric | Value |", "|---|---|"]
    for k, v in agg.items():
        if isinstance(v, float):
            lines.append(f"| {k} | {v:.3f} |")
    path = out_dir / f"{stem}.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--classifier", choices=["hybrid", "llm", "heuristic"])
    ap.add_argument("--strategy", default="balanced",
                    choices=["balanced", "style-heavy", "label-precise", "best-of-3"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--judge", action="store_true", help="also score replies with LLM-as-a-judge")
    ap.add_argument("--min-artifact-f1", type=float, default=0.0, help="exit 1 if below (for CI)")
    args = ap.parse_args()
    result = asyncio.run(run(args))
    path = write_report(result, ROOT / "eval" / "results")
    print("\n" + path.read_text())
    if result["aggregate"].get("artifact_f1", 0) < args.min_artifact_f1:
        sys.exit(1)


if __name__ == "__main__":
    main()
