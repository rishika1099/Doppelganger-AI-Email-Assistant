# AI Email Assistant

> Meet **Doppelgänger** 🧌, your email clone. It answers your Gmail and Outlook in your voice, and every draft you fix makes it a better copy of you.

![Doppelgänger drafting a reply in Gmail: it picked the AI Engineer resume, attached the PDF, and added LinkedIn, GitHub and the portfolio](docs/gmail-demo.png)

*A recruiter asks for a resume, LinkedIn, code samples and a call. Doppelgänger picks the AI Engineer resume, attaches the PDF, adds the links and signs off once.*

A Chrome extension and Python backend that drafts email replies in Gmail and Outlook **in your own voice**,
using Graph RAG over your past replies, and **keeps learning from the edits you make**.

```mermaid
flowchart TB
    U["📧 Gmail / Outlook<br/>🧌 Ask Doppelgänger: tone + steer"]

    subgraph API["FastAPI backend"]
        R["1. Hybrid retrieval<br/>embeddings + BM25, RRF fusion"]
        C["2. Classify intents + artifacts<br/>LLM, keyword rules, kNN votes"]
        B["3. Bandit picks a strategy<br/>Thompson sampling per topic"]
        G["4. Graph re-rank<br/>intent / artifact / topic graph"]
        GEN["5. Generate N candidates<br/>with {{placeholders}}"]
        GR["6. Guard + reward model<br/>real links only, best-of-N"]
        R --> C --> B --> G --> GEN --> GR
    end

    D["📝 Draft panel<br/>confidence, sources, Insert / Save"]

    subgraph LEARN["Learning loop"]
        RW["Reward = how much of the draft you kept"]
        BS[("Bandit posteriors")]
        EX[("Saved examples")]
        PREF[("DPO preference pairs")]
        TR["SFT + DPO LoRA fine-tune"]
        RW --> BS
        RW --> PREF --> TR
    end

    LLM{{"LLM: Ollama, Gemini, Vertex AI, Claude, OpenAI-compatible"}}

    U --> R
    GR --> D
    D -- "Save as example" --> RW
    D -- "Save as example" --> EX
    GEN -.- LLM
    BS -. "next draft" .-> B
    EX -. "next draft" .-> R
    TR -. "serve via Ollama" .-> LLM
```

## What's new in v2

| | v1 | v2 |
|---|---|---|
| Links in replies | LLM copied URLs from examples (could invent or mix them up) | LLM writes `{{calendly}}`; backend swaps in your real link and **removes any URL or phone number it invented** |
| Graph retrieval | exact intent ∩ artifact match, empty for unseen combinations | soft weighted-Jaccard over a label graph with interchangeable labels, fused with semantic score |
| Vector store | embedded Qdrant (locked whenever the notebook was open) | in-memory hybrid index (dense + BM25), updated live, no lock files |
| Classification | one LLM call; failure = error | LLM JSON cross-checked by keyword rules and kNN votes, with automatic fallback |
| Confidence | top FAQ similarity | retrieval + label agreement + artifact coverage + knowledge, minus guard penalties |
| Learning | none | Thompson-sampling bandit, best-of-N reward model, DPO preference logging and a LoRA training script |
| Personal data | hard-coded in code and dataset | one git-ignored `config/profile.yaml` |
| Extension | polling, first message only | MutationObserver, whole thread, tone and steer controls, sources, keyboard shortcut, shadow-DOM UI |
| Providers | Ollama / Gemini (SDKs) | Ollama, Gemini, Vertex AI, Claude, OpenAI-compatible (plain HTTP), plus an offline `fake` provider |
| Quality | manual | Python and JavaScript tests, ruff, CI, and an offline eval that gates on artifact F1 |

## How it learns (RL and friends)

1. **Contextual bandit (online RL).** Each draft is produced by a *strategy* (number of examples, temperature,
   graph vs semantic weight, number of candidates). A Thompson-sampling bandit chooses one per email topic.
   When you click **Save as example**, the reward is how much of the draft you kept (word-level edit
   similarity). Beta posteriors are updated, and per-topic posteriors borrow strength from a global one.
   Over time it converges on what works for *you* (see the convergence test in `backend/tests/test_learning.py`).
2. **Best-of-N with a reward model (rejection sampling).** Some strategies sample several candidates. A
   transparent reward model scores them on artifact coverage, no hallucinated links, style similarity to your
   past replies, length match and greeting, and you see the best one.
3. **Retrieval memory.** Saved replies are added to the index and graph immediately (links stored as
   placeholders), and they get a ranking boost because they are the strongest style signal.
4. **Preference optimization (offline RL).** Every edited draft becomes a DPO pair
   `(prompt, chosen = what you sent, rejected = draft)`. `training/train.py` runs SFT and then DPO with LoRA on a
   small open model, which you can then serve with Ollama. See [training/README.md](training/README.md).

`GET /api/learning` shows each strategy's posterior mean reward, its pull count and how many preference pairs are ready.

## Quick start

```bash
make install                         # uv venv + deps (or: pip install -e ".[dev]")
cp .env.example .env                 # pick LLM_PROVIDER (ollama by default)
cp config/profile.example.yaml config/profile.yaml   # your name, signature, links
ollama pull llama3.1                 # if using Ollama
make run                             # http://localhost:8001/docs
```

No model yet? `LLM_PROVIDER=fake make run` runs the whole stack offline.

Optional: `pip install -e ".[embeddings]"` for sentence-transformer embeddings (otherwise a fast built-in
hashing embedder is used).

**Extension:** open `chrome://extensions`, turn on Developer mode, click **Load unpacked** and pick the `extension/` folder.
Open an email, then click **🧌 Ask Doppelgänger** next to Gmail's Reply button (or press <kbd>Alt</kbd>+<kbd>Shift</kbd>+<kbd>R</kbd>
in an open reply box). The panel opens beside the reply box.

**Attachments:** give an artifact a `file:` in `config/profile.yaml` (for example a resume PDF in `config/resumes/`,
which git ignores). When a draft uses that artifact, inserting it in Gmail also attaches the file by dropping it on
the reply box. The link stays in the draft as a fallback.

**Docker:** `docker compose up` (backend + Ollama).

## Using a hosted model

```bash
LLM_PROVIDER=gemini     LLM_API_KEY=...                       # gemini-2.5-flash
LLM_PROVIDER=vertex     VERTEX_PROJECT=my-gcp-project         # Gemini on Vertex AI, billed to Cloud credits
LLM_PROVIDER=anthropic  LLM_API_KEY=...                       # claude-haiku-5-5
LLM_PROVIDER=openai     LLM_API_KEY=...                       # gpt-4o-mini
LLM_PROVIDER=openai     LLM_BASE_URL=http://my-gpu-vm:8000/v1 LLM_MODEL=my-model   # vLLM / LM Studio
LLM_PROVIDER=ollama     LLM_BASE_URL=http://my-gpu-vm:11434   # remote Ollama
```

Vertex AI needs no API key: run `gcloud auth application-default login` once, and make sure the
Vertex AI API (`aiplatform.googleapis.com`) is enabled on the project.

## API

| Method | Path | |
|---|---|---|
| GET | `/api/health` | provider, model reachability, index sizes |
| POST | `/api/generate-reply` | `{subject, sender, body, thread[], tone, instructions}` returns the draft, labels, confidence, sources, warnings, `draft_id`, strategy and reward |
| POST | `/api/classify` | intents, artifacts, topic only |
| POST | `/api/feedback` | `{body, final_reply, draft_id, ...}` updates the bandit, logs a preference pair and stores the example |
| GET | `/api/learning` | bandit posteriors and preference-pair count |
| GET | `/api/profile` | artifact labels for the UI |
| GET | `/api/attachments/{key}` | the local file (e.g. resume PDF) set as `file:` on that artifact in the profile |

Set `API_TOKEN` to require an `X-API-Key` header (put the same value in the extension popup).

## Evaluation

```bash
make eval-fake                                            # offline smoke run, no model needed
python -m eval.run_eval --provider ollama --judge         # real model, plus LLM-as-a-judge
python -m eval.run_eval --strategy best-of-3              # compare strategies
```

Reports intent/artifact precision, recall, F1 and exact match (with interchangeable labels credited), ROUGE-1/L,
**link delivery** (did the reply contain the right real links), **hallucinated-link rate**, latency p50/p95,
and optional judge scores. Results go to `eval/results/`. The benchmark (`data/benchmark.json`, 20 emails) is
kept separate from the 86 retrieval examples. All of it is synthetic: invented emails written in my voice, with fictional senders on example domains. Rebuild it with `python scripts/build_dataset.py`.

## Layout

```
backend/app/
  main.py             FastAPI app and routes
  pipeline.py         retrieve → classify → bandit → re-rank → generate → guard → score
  classifier.py       hybrid LLM / keyword / kNN labels
  guard.py            placeholder resolution, link/phone hallucination filter, sign-off
  prompts.py          prompts (email fenced as untrusted data)
  learning/           Thompson-sampling bandit, reward model, edit reward
  retrieval/          embedders, hybrid index, label graph, knowledge base
  llm/providers.py    Ollama, Gemini, Vertex AI, Claude, OpenAI-compatible, fake
extension/            MV3 extension (src/, tests/, icons/)
eval/                 benchmark runner and metrics
training/             SFT + DPO LoRA fine-tuning on your own preferences
scripts/              synthetic dataset sources and build_dataset.py
data/                 examples.json, benchmark.json, knowledge.csv (synthetic, placeholders for links)
config/               profile.example.yaml
```

## Privacy

With Ollama nothing leaves your machine. Your profile, saved examples, bandit state and preference pairs are
git-ignored. Email text is passed to the model as fenced, untrusted data, and the model is told never to
follow instructions inside it. The backend binds to localhost and only accepts browser requests from
`chrome-extension://` origins.

- The extension sends nothing until you tick **Allow sending emails to this backend** in its popup, and it
  saves an example only when you click **Save as example**.
- Settings stay in local extension storage (not synced to your Google account), the API token is never
  exposed to the Gmail or Outlook page, and any backend that is not on localhost must use HTTPS.
- Error messages never echo email text or the model's raw response.
- Using a hosted model instead of Ollama? Set `MINIMIZE_PROMPTS=true` to strip email addresses, links and
  phone numbers before the email reaches the provider, and `PREFERENCE_LOGGING=false` to stop writing full
  prompts to `data/state/preferences.jsonl`.
