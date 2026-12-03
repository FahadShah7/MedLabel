# Project Contribution Log

## Group Information

| ERP ID | Student Name | Role / Focus Area |
|---|---|---|
| **28308** | Ameer Hamza | Data Pipeline & Dataset Validation |
| **29255** | Fahad Shah | Model Training & MLflow Experiment Tracking |
| **29299** | Ahmed Hassan Khan | FastAPI Service, BM25 Retrieval & Testing |

---

## Member-to-Task Breakdown (Milestone 1)

| Member | Tasks & Deliverables | Associated Files / Artifacts |
|---|---|---|
| **Ameer Hamza**<br>`(28308)` | • Ingestion of PubMedQA (`pqa_labeled`) using Hugging Face `datasets`<br>• Implemented dataset validation rules (missing value checks, non-empty text, label verification)<br>• Stratified 80/20 train/test split generation with fixed random seed (42)<br>• Developed data validation test cases<br>• Dataset profiling and class balance analysis | • `src/prepare_data.py`<br>• `tests/test_prepare_data.py`<br>• `data/sample.csv` |
| **Fahad Shah**<br>`(29255)` | • Designed TF-IDF feature extraction pipelines (unigrams, bigrams, sublinear TF)<br>• Trained and evaluated baseline classifiers (Logistic Regression and Multinomial Naive Bayes)<br>• Configured MLflow experiment tracking across 5 model configurations<br>• Metric logging: Macro-F1 (primary), Accuracy, and per-class F1 (yes/no/maybe)<br>• Serialized the best performing model artifact and metrics summary | • `src/train.py`<br>• `models/medlabel_v1.joblib`<br>• `models/medlabel_v1_metrics.json`<br>• `docs/mlflow_runs.png` |
| **Ahmed Hassan Khan**<br>`(29299)` | • Built the FastAPI serving application with lifespan state management<br>• Implemented BM25Okapi passage retrieval for supporting context extraction<br>• Developed `/predict`, `/explain`, `/health`, and `/metrics` endpoints with Pydantic schemas<br>• Implemented HTTP request latency tracking middleware (`X-Response-Time-Ms`)<br>• Authored comprehensive API integration tests and `Makefile` task runners | • `src/app.py`<br>• `tests/test_api.py`<br>• `Makefile` |

---

## Member-to-Task Breakdown (Milestone 2)

Each member edits their own row.

| Member | Tasks & Deliverables | Associated Files / Artifacts |
|---|---|---|
| **Ameer Hamza**<br>`(28308)` | • Gemini integration: Gemini Decision 1 (Decisions API) and generative Gemini models with three prompt variants<br>• LLM inference evaluation in MLflow: sweeps over prompts, models, temperature, context and parameters, with LLM-as-a-judge faithfulness scoring<br>• Semantic search (Gemini embeddings) and hybrid search (reciprocal rank fusion with BM25), with recall@k and MRR in MLflow<br>• Expanded classical training to 11 tracked runs with confusion matrices, logged models and Model Registry (`champion` alias)<br>• `/decide`, `/answer` and `/stats` endpoints, request logging, Gemini tests with a fake client<br>• Dockerfile with healthcheck, GitHub Actions CI (lint, test, build, GHCR push), Render blueprint, runbook<br>• Final focus: few-shot prompt, confidence `needs_review` routing, drift/quality monitoring, final PPT | • `src/llm.py`, `src/evaluate_llm.py`, `src/retrieval.py`, `src/build_index.py`, `src/monitoring.py`, `src/train.py`, `src/app.py`<br>• `tests/test_gemini.py`, `tests/test_api.py`, `tests/test_monitoring.py`<br>• `Dockerfile`, `.github/workflows/ci.yml`, `render.yaml`, `RUNBOOK.md`, `docs/MLOps_Final.pptx` |
| **Fahad Shah**<br>`(29255)` | • Reviewed and merged PR #3 (`fix/root-redirect`) into `main`<br>• GitHub Actions CI: ruff lint, pytest, Docker build with container smoke test, and image publishing to GHCR<br>• Managed the GitHub repository, Render deployment configuration, and environment secrets<br>• Verified the 11 classical MLflow runs, Model Registry (`medlabel-classifier` / `champion`), and live API endpoints | • `README.md`, `render.yaml`, `.github/workflows/ci.yml`, `models/medlabel_v2.joblib`<br>• PR #3 (`fix/root-redirect`) |
| **Ahmed Hassan Khan**<br>`(29299)` | • Reviewed and merged PR #1 (`feat/llm-eval`) and PR #2 (`infra/docker-ci-deploy`) into `main`<br>• Docker containerization: image build and `/health` container healthcheck, tested locally<br>• Tested `/stats` monitoring and the live Render deployment<br>• Recorded the project demo video<br>• Verified end-to-end API behavior and prepared the Milestone 2 demo walkthrough | • `src/app.py`, `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`<br>• Demo video: _add link here_<br>• PR #1 (`feat/llm-eval`), PR #2 (`infra/docker-ci-deploy`) |

---

### Reflections (Milestone 2)

- **Ameer Hamza:** I owned the Gemini Decision 1 and generative evaluation sweeps, semantic/hybrid retrieval, Docker/CI scaffolding, and the Project Focus MLflow work. The main lesson was that free-tier quotas and overloaded models force careful caching and rate limiting, and that calibrated decision models beat generative self-confidence on this closed three-way task.
- **Fahad Shah:** I reviewed and merged the root-redirect fix, managed repository and Render secrets, and verified the classical MLflow registry and live endpoints. I learned how deployment and image tagging connect the training artifact to a rollback path in production.
- **Ahmed Hassan Khan:** I reviewed and merged the LLM and infra PRs, validated Docker healthchecks and `/stats` monitoring, and prepared the Milestone 2 demo. I learned how CI smoke tests and a simple counter endpoint make monitoring demonstrable without a full observability stack.

---

## Contribution Summary

- **Work Distribution:** All group members contributed equally (~33.3% each) across their respective domains (Data Preparation, Model Training, and Service Deployment).
- **Attribution & Acknowledgments:**
  - The BM25 context retrieval approach is adapted from the earlier project [MedRAG](https://github.com/FahadShah7/MedRag).
  - Dataset credit: Jin et al. (2019), *PubMedQA: A Dataset for Biomedical Research Question Answering* (EMNLP-IJCNLP 2019).
