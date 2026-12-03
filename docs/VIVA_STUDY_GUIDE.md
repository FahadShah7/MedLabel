# MedLabel — Viva & Presentation Study Guide

Use this to explain **any** part of the system in your own words.  
Live API: `https://medlabel.onrender.com` · Repo: `https://github.com/FahadShah7/MedLabel`

---

## 1. One-minute elevator pitch

> MedLabel answers biomedical research questions as **yes / no / maybe** using PubMed evidence. We built a full MLOps loop: data prep → classical TF-IDF model in MLflow → Gemini Decision 1 and generative Gemini evaluation → FastAPI service with BM25/semantic/hybrid retrieval → Docker → GitHub Actions CI → Render deployment with `/stats` and drift monitoring. Our project focus is extensive MLflow experimentation and LLM-as-a-judge evaluation.

---

## 2. Problem, data, metric

| Topic | What to say |
|---|---|
| Task | Closed 3-class classification: does the abstract support the question with yes, no, or maybe? |
| Dataset | PubMedQA `pqa_labeled`: **1,000** expert-labeled question + abstract pairs |
| Class mix | About **55% yes, 34% no, 11% maybe** (imbalanced) |
| Split | Stratified **80/20**, seed **42** → 800 train / 200 test |
| Metric | **Macro-F1** — averages F1 of yes/no/maybe equally, so “maybe” is not ignored |
| Why not accuracy? | Accuracy is inflated by the majority “yes” class |

**Files:** `src/prepare_data.py`, `data/sample.csv` (full CSVs are generated, not all committed)

**Validation checks:** missing columns, nulls, empty text, bad labels, duplicate `pubid`s.

---

## 3. End-to-end architecture (pipeline walkthrough)

```
PubMedQA
   ↓ prepare_data.py   (validate + stratified split)
   ↓ train.py          (11 TF-IDF runs → medlabel_v2.joblib + MLflow registry)
   ↓ build_index.py    (Gemini embeddings → corpus_embeddings.npz)
   ↓ evaluate_llm.py   (prompt/model/temp/param/retrieval sweeps in MLflow)
   ↓ FastAPI app.py    (loads model + BM25 + embeddings at startup)
   ↓ Docker + CI       (lint, test, build, push to GHCR)
   ↓ Render            (live URL, /health check)
```

**Key idea for viva:** Training is **offline**. At request time we never retrain — we load the saved model once at startup and call Gemini only when needed.

---

## 4. Classical model (`src/train.py`)

### What it is
TF-IDF features of `question + context`, then a linear classifier (mainly logistic regression).

### Why TF-IDF + logistic regression?
Simple, fast, reproducible, enough for a course baseline. Deep learning was not required.

### MLflow experiment `medlabel`
- **11 configurations** (unigrams/bigrams, C values, class weight, char n-grams, question-only, Complement NB, linear SVM, etc.)
- Logs parameters, macro-F1, accuracy, per-class F1, confusion matrix, model artifact
- Best run registered as **`medlabel-classifier`** with alias **`champion`**
- Saved file: `models/medlabel_v2.joblib` (v1 kept for rollback)

### Numbers to remember
| Model | Macro-F1 (test) |
|---|---|
| Best classical (logreg_uni_C1) | **~0.40** |
| Weak “maybe” class | hard for classical models |

### If asked “why is F1 low?”
PubMedQA is hard; “maybe” is rare and ambiguous; TF-IDF cannot understand deep medical reasoning. LLMs do better when they see the gold abstract.

---

## 5. Gemini models (`src/llm.py`)

### Two ways to answer

| Mode | Model | Endpoint | Output |
|---|---|---|---|
| **Decision** | `gemini-decision-1` | `/decide` | Label + **calibrated** probabilities (no free text, no temperature) |
| **Generative** | `gemini-3.5-flash-lite` (default) | `/answer` | Label + self-reported confidence + **rationale** (has temperature) |

### Prompts we compared
1. **plain** — bare question  
2. **criteria** — adds definitions of yes/no/maybe  
3. **expert** — system persona as biomedical reviewer  
4. **fewshot** — criteria + one worked example per label (from **train** only, no test leak)

### LLM-as-a-judge
Gemini Decision 1 scores how **faithful** a rationale is to the abstract (0–1). Used in evaluation and sampled in production on `/answer`.

### Retries
`_with_retry` retries on 429/5xx / RESOURCE_EXHAUSTED / UNAVAILABLE (free-tier limits and overload).

### If asked “Decision 1 vs generative?”
- Decision 1 is built for closed choices and returns **calibrated** probs → better for the primary decision.  
- Generative is better when you need an **explanation**.  
- On 50-Q sample, Decision 1 plain was best (F1 ~0.613). On **full 200-Q** set, generative edged F1 (~0.694) but Decision 1 stayed best calibrated (ECE ~0.029).

---

## 6. LLM evaluation in MLflow (`src/evaluate_llm.py`)

### Why “inference eval” not “training loops”?
For LLM/RAG projects the course requires testing how **prompts, models, parameters, temperature** change outputs.

### Sweeps (one factor at a time)
| Sweep | What changes |
|---|---|
| prompts | plain / criteria / expert / fewshot |
| models | TF-IDF vs Decision 1 vs generative models |
| temperature | 0.0 → 2.0 (with repeats for stability) |
| parameters | top_p, retrieved k |
| context | none / retrieved / gold abstract |
| retrieval | BM25 / semantic / hybrid |

### Metrics logged
macro-F1, accuracy, per-class F1, invalid rate, maybe rate, mean confidence, **calibration error (ECE)**, latency, tokens, **label stability**, **judge faithfulness**, confusion matrix, prediction table, prompt text, traces.

### Cache
Responses cached in `.cache/llm_eval.jsonl` so reruns are free and reproducible.

### Experiments
- `medlabel-llm-eval` — 50-question sweeps (main story)  
- `medlabel-llm-eval-full` — confirmation on **200** test questions  
- `medlabel-retrieval` — recall@k / MRR of BM25 vs semantic vs hybrid  

### Headline numbers (memorize these)

**50-question sample**
| Run | Macro-F1 | Calibration |
|---|---|---|
| Decision 1 plain | **0.613** | **0.043** |
| Generative criteria | 0.587 | 0.205 |
| TF-IDF | 0.340 | ~0.10 |

**Full 200-question set**
| Run | Macro-F1 | Calibration |
|---|---|---|
| Generative criteria | **0.694** | 0.135 |
| Decision 1 plain | 0.681 | **0.029** |
| TF-IDF | 0.403 | 0.087 |

**Retrieval quality (200 Qs, find own abstract among 1000)**
| Method | Recall@1 | MRR |
|---|---|---|
| Semantic | **0.995** | **0.998** |
| Hybrid | 0.970 | 0.978 |
| BM25 | 0.950 | 0.964 |

---

## 7. Retrieval (`src/retrieval.py`, `src/build_index.py`)

### Three methods
1. **BM25** — keyword scores (rank_bm25). No API key. Default in API.  
2. **Semantic** — cosine similarity of Gemini embeddings (`gemini-embedding-001`, 768-d). Abstracts precomputed once into `models/corpus_embeddings.npz`. Only the question is embedded at query time.  
3. **Hybrid** — reciprocal rank fusion: score = Σ 1/(60 + rank) from BM25 and semantic.

### Why no vector database?
Only **1,000** abstracts (~1.5 MB). Exact NumPy search is fast enough and exact. FAISS/Qdrant would matter at 100k+ docs.

### Critical finding
If we **exclude** the question’s own abstract, every model’s F1 collapses (~0.16–0.30). Related papers ≠ the answer. Retrieval must find **the** study.

### API fields
`"retrieval": "bm25" | "semantic" | "hybrid"`, `"k": 1–10` on `/predict`, `/decide`, `/answer`, `/explain`.

---

## 8. FastAPI service (`src/app.py`)

### Startup (lifespan)
Loads once: model joblib, BM25/corpus, embedding index, Gemini client (if key), drift + quality monitors.

### Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web console (`src/static/index.html`): ask a question, pick the model and search method; menu links to Swagger at `/docs` |
| `/health` | GET | Status, model version, corpus size, Gemini/index flags |
| `/predict` | POST | Classical TF-IDF prediction |
| `/decide` | POST | Gemini Decision 1 |
| `/answer` | POST | Generative label + rationale (+ optional prompt) |
| `/explain` | POST | Top passages only |
| `/stats` | GET | Request count, errors, latency, labels, drift/quality summary |
| `/drift` | GET | Detailed input-drift report |
| `/metrics` | GET | Small subset of stats (Milestone 1) |

### Request validation
Pydantic: question length 5–1000, temperature 0–2, etc. Bad input → **422**.

### Context resolution
1. If client sends `context` → use it (`context_source=provided`)  
2. Else retrieve top-k (`context_source=retrieved`)

### `needs_review`
If confidence **&lt; 0.55** on `/predict` or `/decide`, response sets `needs_review=true` (human review flag).

### Errors
- No Gemini key → **503** on Gemini/semantic endpoints  
- Upstream Gemini failure → **502**

### Auto docs
`/docs` (Swagger) — use this in demos.

---

## 9. Monitoring (`src/monitoring.py`)

### Request monitoring (`/stats`)
In-memory counters: requests, errors, total latency, per-endpoint latency, predicted labels. Also JSON log lines + `X-Response-Time-Ms` header.

**Demo line:** “I send a few `/predict`s, open `/stats`, count goes up.”

### Input drift (`/drift`)
Compares recent questions to **training** questions after ≥30 samples:
- Question-length **PSI**
- **Out-of-vocabulary** rate vs TF-IDF vocab
- Predicted-label mix **PSI**

Statuses: `insufficient_data` → `ok` → `warning` → `drift`. Drift logs a warning JSON event.

### Answer quality
About **20%** of `/answer` calls (configurable `JUDGE_SAMPLE_RATE`) are judged in the background for faithfulness. Low mean score raises a quality alert.

**If asked “is this Prometheus?”**  
No — course only needs minimal monitoring. We chose a counter endpoint + logs + simple drift, which is demonstrable in grading.

---

## 10. Docker

### Dockerfile idea
Multi-stage:
1. **data stage** — install datasets, run `prepare_data.py` (or fall back to sample)  
2. **runtime stage** — slim Python 3.11, copy deps + `src` + `models` + data, non-root user, expose 8000  

### HEALTHCHECK
Hits `/health` every 15s. `docker ps` shows **`(healthy)`**.

### One command (from README)
```bash
docker build -t medlabel . && docker run -p 8000:8000 -e GEMINI_API_KEY=<key> medlabel
```

### Image size / content
Includes trained model + embedding index so semantic search works in the container.

---

## 11. CI/CD (`.github/workflows/ci.yml`)

### Jobs (in order)
1. **lint** — `ruff check .`  
2. **test** — `pytest` (Gemini uses a **fake client**; no API key in CI)  
3. **build** — `docker build`, run container, wait healthy, smoke-test `/health`, `/predict`, `/stats`, `/drift`, then push to **GHCR** on pushes to `main` / tags  

### Tags / images
- `ghcr.io/fahadshah7/medlabel:latest`  
- `ghcr.io/fahadshah7/medlabel:sha-...`  
- `ghcr.io/fahadshah7/medlabel:v2.0-milestone2` and `:v3.0-final` (current release)  

### Branching
`feat/`, `fix/`, `infra/` branches → peer-reviewed PRs into `main`.

---

## 12. Deployment & ops

### Where
**Render** free Docker web service, health check `/health`.  
Live: `https://medlabel.onrender.com`

### Secrets
`GEMINI_API_KEY` set in Render dashboard (not committed).

### Cold start
Free tier sleeps after inactivity → first request can take ~1 minute. **Wake `/health` before demos/video.**

### Redeploy / rollback (`RUNBOOK.md`)
- Redeploy: Manual Deploy latest commit (or blueprint auto-deploy when connected)  
- Rollback: redeploy previous GHCR image tag, or set `MODEL_PATH` to `medlabel_v1.joblib`

---

## 13. Project Focus (what makes us different)

**Focus:** extensive MLflow experimentation comparing classical vs Gemini Decision 1 vs generative Gemini, plus LLM-as-a-judge, plus retrieval and production monitoring.

Beyond baseline we also have:
- Semantic + hybrid search  
- Few-shot prompt  
- Confidence `needs_review`  
- Drift + quality monitors  
- Full 200-question confirmation experiment  

**How we demonstrate:** MLflow UI + live side-by-side `/predict`, `/decide`, `/answer`.

---

## 14. Design trade-offs (pick one for the talk)

### Trade-off A — Decision 1 vs generative as primary answerer
**Chose Decision 1 for the closed task** (calibration). Kept generative for explanations + judge.

### Trade-off B — NumPy embeddings vs vector DB
**Chose NumPy** for 1k docs: simple, exact, ships in Docker. Scale later with FAISS/Qdrant.

### Trade-off C — Render free vs paid VM
**Chose Render free** for cost; accept cold starts. Enough for grading.

### Trade-off D — Macro-F1 vs accuracy
**Chose macro-F1** because of class imbalance and hard “maybe” class.

---

## 15. Tests (what they cover)

~46 pytest tests:
- **Data:** validation, split reproducibility, profiling  
- **API:** model load, `/predict`, `/explain`, 422, `/health`, `/stats`, web console at `/`, `needs_review`  
- **Gemini:** fake client for `/decide`/`/answer`, prompts, few-shot, 502/503, semantic/hybrid  
- **Monitoring:** PSI, OOV, `/drift`, quality fields  

**Command:** `make test` or `pytest -v`

---

## 16. File map (quick “where is X?”)

| Concern | File |
|---|---|
| Data prep / split | `src/prepare_data.py` |
| Classical training + MLflow | `src/train.py` |
| Gemini Decision / generate / embed / judge | `src/llm.py` |
| LLM sweeps | `src/evaluate_llm.py` |
| BM25 / semantic / hybrid | `src/retrieval.py` |
| Build embedding index | `src/build_index.py` |
| API | `src/app.py` |
| Drift / quality | `src/monitoring.py` |
| Docker | `Dockerfile` |
| CI | `.github/workflows/ci.yml` |
| Render | `render.yaml` |
| Ops | `RUNBOOK.md` |
| Results & focus | `README.md` |
| Who did what | `CONTRIBUTION.md` |
| AI tools used | `AI_USAGE.md` |
| Final slides | `docs/MLOps_Final.pptx` |

---

## 17. Demo script (safe order)

1. Open `https://medlabel.onrender.com/health` (wake + show status)  
2. `/docs` → Try `/predict`  
3. `/explain` with `"retrieval":"semantic"`  
4. Same question on `/decide` then `/answer`  
5. `/stats` (counts rose) and `/drift`  
6. Local (optional): `docker ps` shows `(healthy)`  
7. GitHub Actions: lint/test/build green on latest tag  

**Never show API keys on screen.**

---

## 18. Likely viva questions (short answers)

**Q: What happens if GEMINI_API_KEY is missing?**  
A: `/predict`, BM25 `/explain`, `/health`, `/stats` still work. `/decide`, `/answer`, semantic/hybrid return 503.

**Q: Does the API retrain on each request?**  
A: No. Model is loaded once at startup from disk.

**Q: Why seed 42?**  
A: Reproducible stratified split so everyone gets the same train/test.

**Q: Why cache LLM evals?**  
A: Free-tier quotas; also makes reruns identical for MLflow logging.

**Q: What is calibration error?**  
A: How far predicted confidence is from true accuracy. Decision 1 is well calibrated; generative self-confidence is often overconfident.

**Q: Why exclude own abstract in retrieval eval?**  
A: To simulate a new question. In the API, a PubMedQA question can retrieve its own abstract because the corpus is the same dataset — we state that as a limitation.

**Q: What is your Project Focus?**  
A: Extensive MLflow comparison of classical vs Gemini Decision 1 vs generative models, with LLM-as-a-judge, plus retrieval and production monitoring.

**Q: How do you roll back a bad deploy?**  
A: Deploy a previous GHCR image tag (e.g. `v2.0-milestone2`) or switch `MODEL_PATH` to `medlabel_v1.joblib` — see RUNBOOK.

**Q: Who wrote what?**  
A: Point to `CONTRIBUTION.md`. Still be able to explain teammates’ parts for the viva.

---

## 19. Limitations (say these honestly)

- Classical macro-F1 is modest (~0.40); “maybe” is hard.  
- Free-tier rate limits affect latency numbers.  
- Retrieval corpus = same dataset → own-abstract leakage possible in live API.  
- Generative confidence is self-reported, not calibrated.  
- In-memory `/stats` resets on restart.  
- Demo only — **not for clinical use**.

---

## 20. 30-second closing

> We took PubMedQA from a notebook idea to a monitored, containerized API on Render, with real MLflow experiments comparing classical and Gemini models. Decision models give calibrated answers; generative models give explanations we can judge for faithfulness; semantic search finds the right abstract almost every time. The full pipeline is reproducible from the README with Docker and CI.

---

*Read this once out loud. Then open the live `/docs` and practice the demo without notes.*
