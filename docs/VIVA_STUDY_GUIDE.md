# MedLabel — Viva & Presentation Study Guide

Use this to explain **any** part of the system in your own words.  
Live API: `https://medlabel.onrender.com` · Repo: `https://github.com/FahadShah7/MedLabel`

---

## 1. One-minute elevator pitch

> MedLabel answers biomedical research questions as **yes / no / maybe** using PubMed evidence. We built a full MLOps loop: data prep → classical TF-IDF model in MLflow → Gemini Decision 1 and generative Gemini evaluation → FastAPI service with BM25/semantic/hybrid retrieval → Docker → GitHub Actions CI → Render deployment with `/stats` and sampled LLM-judge quality monitoring. Our project focus is extensive MLflow experimentation and LLM-as-a-judge evaluation.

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
   ↓ tune.py           (5-fold CV grid search → medlabel_v3.joblib, new champion)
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
- Best run registered as **`medlabel-classifier`** version 1 (`models/medlabel_v2.joblib`)

### Cross-validated tuning, experiment `medlabel-tuning` (`src/tune.py`, `make tune`)
- `GridSearchCV` over 96 combinations: `C` (0.3, 1, 3, 10), unigrams vs bigrams, `min_df` (1, 2, 5), `max_df` (0.5, 1.0), English stop words or not
- Each scored by **5-fold stratified CV on the 800 training questions only**; the test set is used once, at the end
- Winner: **C=3**, unigrams, `min_df=2`, no stop-word removal. Refit on all training data → `models/medlabel_v3.joblib`, registry **version 2**, alias **`champion`**; this is what the API serves
- Each candidate is a nested MLflow run; the parent run has `cv_top15.png`, the CV results table and the confusion matrix

### Numbers to remember
| Model | CV macro-F1 | Macro-F1 (test) | Accuracy |
|---|---|---|---|
| logreg_uni_C1 (v2, Milestone 2) | 0.406 ± 0.045 | 0.403 | 0.515 |
| **logreg_cv_tuned (v3, served)** | **0.420 ± 0.052** | **0.428** | **0.555** |

Per-class F1 of v3: yes 0.678, no 0.406, maybe 0.200 (all up from v2). The "maybe" class is still hard for classical models.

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
| TF-IDF (v3) | 0.356 | ~0.10 |

**Full 200-question set**
| Run | Macro-F1 | Calibration |
|---|---|---|
| Generative criteria | **0.694** | 0.135 |
| Decision 1 plain | 0.681 | **0.029** |
| TF-IDF (v3) | 0.428 | 0.054 |

The TF-IDF rows were re-run with the CV-tuned v3 model (they were 0.340 and 0.403 with v2). Gemini rows are unchanged: tuning the classical model does not affect them.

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
Loads once: model joblib, BM25/corpus, embedding index, Gemini client (if key), answer-quality monitor.

### Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web console (`src/static/index.html`): ask a question, pick the model and search method; menu links to Swagger at `/docs` |
| `/health` | GET | Status, model version, corpus size, Gemini/index flags |
| `/predict` | POST | Classical TF-IDF prediction |
| `/decide` | POST | Gemini Decision 1 |
| `/answer` | POST | Generative label + rationale (+ optional prompt) |
| `/explain` | POST | Top passages only |
| `/stats` | GET | Request count, errors, latency, labels, answer-quality summary |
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

### Answer quality
About **20%** of `/answer` calls (configurable `JUDGE_SAMPLE_RATE`) are judged in the background for faithfulness. Low mean score raises a quality alert.

**If asked “is this Prometheus?”**  
No — course only needs minimal monitoring. We chose a counter endpoint + logs + sampled LLM-judge quality, which is demonstrable in grading.

**If asked “why no drift endpoint?”**  
We removed it. The questions are answered from retrieved evidence by Gemini at request time, so the generative and decision models are not trained on our data and there is no training distribution for them to drift from. For a RAG system, the useful production signal is answer quality, which the sampled LLM judge measures directly.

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
3. **build** — `docker build`, run container, wait healthy, smoke-test `/health`, `/predict`, `/stats`, then push to **GHCR** on pushes to `main` / tags  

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
- Cross-validated hyperparameter tuning (test macro-F1 0.403 → 0.428)  
- Sampled LLM-judge quality monitor  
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
- **Monitoring:** quality alert, background judging, `/drift` is gone (404)  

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
| CV tuning | `src/tune.py`, `src/cross_validate.py` |
| Answer quality | `src/monitoring.py` |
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
5. `/stats` (counts rose, `answer_quality`)  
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

## 18b. Hard viva questions (practise these out loud)

### Data and metric

**Q: Why macro-F1 and not weighted-F1?**  
A: Weighted-F1 weights each class by its size, so "yes" (55%) dominates again. Macro-F1 gives yes, no and maybe equal weight, so a model that ignores "maybe" is punished.

**Q: Your test set has 200 questions and only about 22 "maybe". How reliable are your numbers?**  
A: Not very precise. One "maybe" question flipping changes maybe-F1 by several points. That is why we say the top six classical runs (0.388–0.403) are probably tied, and why we confirmed the 50-question LLM sweep on all 200. For the classical model we added 5-fold cross-validation: the fold-to-fold spread is up to ±0.045, bigger than the gap between the top six runs, which confirms they are tied. For the LLM runs we did not add confidence intervals (each extra run costs Gemini quota).

**Q: You picked the champion on the test set. Isn't that data leakage?**  
A: Picking on the test set alone would be selection bias, so we checked it with 5-fold stratified cross-validation on the 800 training questions only (`src/cross_validate.py`, `make cv`, MLflow experiment `medlabel-cv`). CV picks the same champion, `logreg_uni_C1` (0.406 ± 0.045 CV vs 0.403 test), and every config's test score sits within about one standard deviation of its CV mean, so the test set did not mislead us. The served model now goes further: `src/tune.py` picks hyperparameters by CV alone and only then scores the winner once on the test set, so its 0.428 involves no test-set selection at all.

**Q: How did cross-validation improve the model?**  
A: The 11 hand-picked runs changed one setting at a time. `GridSearchCV` tried 96 combinations, each judged by 5-fold CV on training data. It found that weaker regularisation (C=3 instead of 1) works better: CV macro-F1 0.420 vs 0.406, test 0.428 vs 0.403, accuracy 0.555 vs 0.515, and every class's F1 improved. The gain is about half a fold standard deviation, so we call it modest but consistent, not a big jump.

**Q: Why average over 5 folds instead of one validation split?**  
A: With 800 training questions and about 88 "maybe", a single validation split of 160 has only about 18 "maybe" questions, so its score is noisy. Five folds use every training question for validation once and give a mean and a standard deviation, so we can see how stable a setting is. Stratification keeps the yes/no/maybe ratio the same in every fold.

**Q: Why not use cross-validation for the Gemini runs too?**  
A: Nothing is trained on the Gemini side, so there is nothing to fit per fold; CV is for choosing a trained model. What matters there is test-set size, which is why we confirmed on all 200 questions.

**Q: Does the abstract give away the answer?**  
A: No. We use PubMedQA's `contexts` (the abstract without its conclusion). The conclusion (`long_answer`) is never fed to the model (`src/prepare_data.py`).

**Q: Why stratified splitting?**  
A: "maybe" is only 11%. A random split could leave the test set with very few "maybe" questions; stratifying keeps 55/34/11 in both sets.

### Classical model

**Q: Why does removing class weighting raise accuracy but drop macro-F1 (0.403 → 0.304)?**  
A: Without `class_weight="balanced"` the model just predicts the majority classes and stops predicting "maybe". Accuracy rises because "yes" is common; maybe-F1 falls to near zero, which drags macro-F1 down.

**Q: The question-only model scores 0.381, almost the same as with the abstract. What does that tell you?**  
A: TF-IDF mostly learns wording patterns in the question, not evidence from the abstract. It can't reason over the abstract, which is why the LLMs (which read the evidence) win by about 0.25 on the full test set (0.681–0.694 vs 0.428).

**Q: What do `sublinear_tf=True` and `min_df=2` do?**  
A: `sublinear_tf` uses 1 + log(term count), so a word repeated ten times doesn't count ten times. `min_df=2` drops words that appear in only one document, removing typos and one-off noise.

**Q: Why not BioBERT or fine-tuning?**  
A: The course says a simple scikit-learn model is enough, and fine-tuning needs a GPU. Our modern-model comparison is the Gemini part; the classical model is the cheap, fast, offline baseline.

**Q: The file is `medlabel_v2.joblib` but the registry says Version 1. Why?**  
A: "v2" is our file name for the Milestone 2 model (v1 was Milestone 1). The registry was created in Milestone 2, so its first registered version is 1. The CV-tuned `medlabel_v3.joblib` is registry version 2 and holds the `champion` alias; `/health` reports `model_version: medlabel_v3`.

### Gemini and LLM evaluation

**Q: How exactly do you compute calibration error?**  
A: It checks whether the model's confidence can be trusted. If the model says "I'm 80% sure" on many questions, it should be right on about 80% of them.  
1. Put every answer into one of 5 groups by its confidence: 0–20%, 20–40%, 40–60%, 60–80%, 80–100%.  
2. In each group, compare how sure the model said it was (average confidence) with how often it was actually right (accuracy).  
3. The difference is that group's error. Example: average confidence 90% but only 70% correct gives an error of 0.20 (overconfident).  
4. Average the group errors, giving bigger groups more weight.  

0 means the confidence is honest. Decision 1 scored 0.029 (its 90% really means about 90%); the generative model scored 0.135 (it says it's more sure than it really is). Code: `expected_calibration_error` in `src/evaluate_llm.py`.

**Q: Why is the generative model's confidence badly calibrated?**  
A: It reports its own confidence as a number in the JSON; nothing forces that number to match how often it is right. Decision 1 returns probabilities over the options, which is what calibration measures.

**Q: At temperature 0 the label still changed on 6% of questions. How?**  
A: Temperature 0 is greedy decoding, but hosted LLMs are not perfectly deterministic (batching and floating-point differences on the server). That is why we measured label stability with repeats instead of assuming it.

**Q: You use Gemini to judge Gemini. Isn't that biased?**  
A: There is a risk of self-preference bias. We reduce it slightly by using a different model as judge (Decision 1 judging Flash Lite rationales) and by asking a narrow question (is the rationale supported by this abstract?). The proper check is to hand-label a sample and measure agreement with the judge; we have not done that.

**Q: Could Gemini have memorised PubMedQA (data contamination)?**  
A: Possible, since the dataset is public since 2019. But with no abstract the generative model answered "maybe" every time (macro-F1 0.061), so it is not recalling answers from memory; it relies on the abstract we give it.

**Q: Why did the simplest prompt work best for Decision 1?**  
A: Adding definitions (`criteria`) or an expert persona pushed it towards "maybe" (maybe rate 0.10 → 0.26 → 0.30), which hurt accuracy. More instructions are not automatically better.

**Q: Are your 50-question sweep differences significant?**  
A: Small differences are not. There are only 5 "maybe" questions in the sample. That is why we re-ran the key comparisons on all 200 test questions (`medlabel-llm-eval-full`).

**Q: Don't cached responses make your latency numbers fake?**  
A: Latency is recorded on the original call and stored with the response. The bigger caveat is that free-tier rate-limit waits are included, so latency is not comparable between runs; we say that in the README.

### Retrieval

**Q: Recall@1 of 0.995 sounds too good. Why so high?**  
A: Every question was written from one of the 1,000 abstracts in the corpus, so the right abstract is always present and shares the topic. For a brand-new question whose study is not in the corpus, recall would be far lower. That is why we also tested excluding the own abstract.

**Q: Why k = 60 in reciprocal rank fusion?**  
A: It's the standard value from the original RRF paper (Cormack et al., 2009). It stops the top rank of one list from dominating. We did not tune it.

**Q: Why is hybrid worse than semantic alone?**  
A: RRF weights both lists equally. When BM25 ranks a wrong abstract first, fusion can pull that wrong abstract up. Semantic alone is already near perfect here, so BM25 mostly adds noise.

**Q: How would retrieval scale to 10 million abstracts?**  
A: An exact NumPy scan stops working. 10M × 768 floats × 4 bytes is about 30 GB. We would use an approximate nearest-neighbour index (FAISS or HNSW) in a vector database, and precompute embeddings in batches.

### Serving and security

**Q: What happens if Gemini is down or the quota is exhausted?**  
A: `/decide` and `/answer` return 502 with a clear message; `/predict` and BM25 `/explain` keep working because they are local. The console shows the error, and the user can switch the model to TF-IDF and search to BM25.

**Q: Is the API safe from prompt injection?**  
A: Only partly. The question goes into the Gemini prompt, so someone could try to inject instructions. But the response is forced into a strict JSON schema with only yes/no/maybe labels, so the worst case is a wrong label, not arbitrary output. We validate length (5–1,000 characters) with Pydantic.

**Q: What's missing for real production use?**  
A: Authentication and rate limiting, persistent metrics (Prometheus or a time-series store), a validation split for model selection, hand-checked judge labels, an ANN index for a bigger corpus, and a staged rollout (canary) instead of manual deploys.

**Q: Is the in-memory `/stats` dict safe with concurrent requests?**  
A: FastAPI runs sync endpoints in a thread pool, so counter updates could race in rare cases and miss a count. For a demo service that's acceptable; production would use atomic metrics (Prometheus client) instead.

### Monitoring

**Q: Can you detect when the model becomes wrong in production?**  
A: Not directly. There are no true labels in production, so we can't compute live accuracy. We monitor proxies: the predicted-label mix on `/stats`, `needs_review` for low-confidence answers, and LLM-judge faithfulness of sampled `/answer` rationales. Real accuracy needs human-labelled feedback.

### Docker, CI and deployment

**Q: Why a multi-stage Dockerfile?**  
A: Stage 1 downloads PubMedQA with the heavy `datasets` library and writes CSVs. The final image copies only the CSVs, so `datasets` is not shipped and the serving image stays smaller.

**Q: Why run as a non-root user?**  
A: If someone exploited the app, they would not have root inside the container. It's a standard container security practice.

**Q: Why commit the model file to Git instead of pulling it from the MLflow registry?**  
A: Our MLflow runs locally, so Render can't reach it. Copying the file into the image makes it self-contained and reproducible: the image tag fully defines code + model. Trade-off: model updates need a rebuild, and the repo carries a binary file.

**Q: Are your builds reproducible?**  
A: Partly. scikit-learn (1.6.1) and rank-bm25 are pinned, because the saved model must load with the same scikit-learn version. Other packages use minimum versions (`>=`), so two builds months apart could differ. A lock file would fix that.

**Q: Docker HEALTHCHECK vs Render's health check: what's the difference?**  
A: Both call `/health`. Docker's marks the container healthy or unhealthy (used in CI before the smoke test). Render's decides whether a new deploy goes Live; if it fails, Render keeps the old version running.

**Q: Why is CI not deploying automatically?**  
A: Render was connected via a public repo URL, so it is not notified of pushes. We deploy manually after CI passes. Using the Render deploy hook from CI, or the blueprint with Render's GitHub app, would make it automatic.

---

## 19. Limitations (say these honestly)

- Classical macro-F1 is modest (0.428 after CV tuning; was 0.403); “maybe” is hard.  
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
