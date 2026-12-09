# AI Usage

This file records how AI tools were used in the MedLabel project, as required by the course and promised in our Milestone 0 proposal. It covers Milestone 1, Milestone 2, and the final focus work.

## Summary

We used **Claude (Anthropic)** as an assistant throughout Milestone 1. Claude drafted most of the code and documentation. The team ran every script, executed the tests, trained the models, checked the outputs and made the final decisions about what went into the repository. We did not write everything from scratch, and we do not claim to have.

The proposal said AI would be used for "boilerplate, debugging and documentation drafting", and that every AI-suggested change would be reviewed and understood by the group. In practice, AI was used a little more heavily for first drafts of code than that wording suggests, so we state it plainly here.

## Where AI was used

| Area | What the AI did | What we did |
|---|---|---|
| Project structure | Suggested the folder layout and the feature-branch workflow | Created the repo, branch `feat/api-predict`, and the commits |
| `src/prepare_data.py` | Drafted the script: dataset loading, validation checks, stratified 80/20 split with seed 42 | Ran it, checked the 800/200 split and the class mix (55% yes, 34% no, 11% maybe) |
| `src/train.py` | Drafted the TF-IDF + logistic regression pipeline, the five MLflow runs and the best-run selection | Ran the training in Google Colab, downloaded `mlflow.db`, inspected the runs in the MLflow UI |
| `src/app.py` | Drafted the FastAPI service: `/predict`, `/explain`, `/health`, `/metrics`, Pydantic validation, BM25 retrieval | Ran the service locally, tried the endpoints in `/docs` |
| `tests/` | Drafted the 12 pytest tests (4 data validation, 8 API) | Ran them with `make test` and confirmed all pass |
| Makefile and `requirements.txt` | Drafted the targets and suggested pinning `scikit-learn==1.6.1` | Ran `make setup`, `data`, `train`, `test`, `lint`, `run` |
| README | Drafted the text, results tables and limitations section | Checked the numbers against the MLflow runs and metrics JSON |
| Debugging | Helped diagnose a missing virtual environment, a zsh quirk that broke a `.gitignore` command, a truncated terminal paste and a hidden `.env.example` pattern | Applied the fixes and confirmed they worked |
| Linting | Suggested the fix for the one style issue ruff reported (`Optional[str]` to `str | None`) | Re-ran ruff until clean |
| Presentation | Helped build the Milestone 1 slide deck and a study guide | Reviewed the content against the repo |

## Where AI was not used

- **The data.** PubMedQA and its expert labels come from the dataset authors. AI did not create or alter any data.
- **Running experiments.** The training runs and the MLflow results are real outputs from our own runs. We did not take any numbers from the AI.
- **The decision to use a simple model.** This was made in the proposal so the project would focus on the pipeline.

## How we checked AI output

- Ran the code ourselves instead of trusting it. Tests passing and `make run` working were the bar, not how the code looked.
- Read the results rather than copying them. For example, we noticed that Naive Bayes predicts "yes" for nearly everything, and that the four logistic regression runs are within 0.015 macro-F1 of each other, which is probably noise on 200 test questions.
- Reviewed what was staged before committing. A temporary stand-in script (`scripts/make_dummy_model.py`) had been staged at one point and was removed. A wrong screenshot nearly got committed and was caught before it was.
- Checked the commit history with `git log --stat` and `git show 48762b2 --stat` so nothing stray remained.

## Known limits of the AI-assisted work

These are things we found or know about, and they are also listed in the README:

- Macro-F1 is modest (0.43 after CV tuning; was 0.40), and "maybe" is still weak (0.20).
- The Milestone 2 champion was selected on the test set. The served v3 model was chosen by 5-fold CV on training data only, so its test score is not optimistic from selection.
- Training used each question's own abstract, but the API without a context uses retrieved passages that may come from a different abstract.
- In the demo, retrieval can find a dataset question's own abstract because the corpus is the same dataset.
- Confidence scores are not calibrated.
- `train.py` and retrieval quality are not covered by tests.

## Third-party ideas and libraries

- **PubMedQA** (dataset), loaded through the Hugging Face `datasets` library.
- **MedRAG**: the retrieval idea is reused from the earlier MedRAG project and credited in the README. No code was copied without attribution.
- **Libraries:** scikit-learn, MLflow, FastAPI, Pydantic, rank-bm25, pytest, ruff.

## Milestone 2

Tool: **Cursor** (agent mode, Claude model), plus **Claude in Chrome** to navigate the MLflow UI and take screenshots.

| Area | What the AI did | What we did |
|---|---|---|
| Gemini integration (`src/llm.py`) | Drafted the Gemini Decision 1 and generative Gemini calls, the three prompt variants and the LLM-as-a-judge rubric, after reading the Decisions API docs | Chose the models and prompt wording, created the API key, ran real requests and checked the answers |
| LLM evaluation (`src/evaluate_llm.py`) | Drafted the one-factor-at-a-time sweeps, metrics (macro-F1, calibration error, label stability, latency, tokens) and MLflow logging | Ran the sweeps, compared runs in the MLflow UI and wrote up the findings |
| Training (`src/train.py`) | Added six new configurations, artifact logging and Model Registry | Re-ran training and confirmed the Milestone 1 numbers reproduce |
| API, Docker, CI, deployment | Drafted `/decide`, `/answer`, `/stats`, the Dockerfile, `ci.yml`, `render.yaml` and `RUNBOOK.md` | Deployed to Render, checked CI runs, tested the live endpoints |
| Tests | Drafted Gemini tests with a fake client and `/stats` tests | Ran them locally and in CI |
| Debugging | Worked around Windows Application Control blocking compiled packages and a full system drive | Approved and verified the fixes |
| Drift and quality monitoring | Drafted `src/monitoring.py`, `/drift`, sampled LLM-judge background tasks and tests | Reviewed the PSI thresholds, ran the monitoring tests and checked `/stats` fields |
| Few-shot prompt and confidence routing | Drafted the few-shot examples, `needs_review` flag and presentation deck | Chose the examples from the training split, set the 0.55 threshold and checked the live API |
| Cross-validated tuning (`src/tune.py`) | Drafted the 5-fold `GridSearchCV` search, nested MLflow logging and registration of `medlabel_v3` | Chose to tune by CV only, ran it, compared v2 and v3 in MLflow and confirmed the test score was used once |
| Removing `/drift` | Removed the drift monitor, endpoint, console widget, tests and docs | Decided that input drift does not fit a RAG system that is not trained on our data, kept the LLM-judge quality monitor |

AI was not used to produce any evaluation numbers. All metrics in the README come from our own MLflow runs.

## Team members

Each member should add a short note on how they personally used AI. Edit your own line only.

| Member | ERP ID | AI use and what I verified myself |
|---|---|---|
| Ameer Hamza | 28308 | Used AI assistance for small data-pipeline improvements and tests. Ran the tests and checked the split and class balance myself. |
| Fahad Shah | 29255 | Used AI assistance to review Milestone 2 documentation and deployment steps. Verified the MLflow runs, Model Registry, and live Render endpoints myself. |
| Ahmed Hassan Khan | 29299 | Used AI assistance for PowerShell/Docker command troubleshooting and preparing the Milestone 2 demo walkthrough. Ran the Docker build, healthcheck, `/stats` monitoring, and live Render endpoint checks myself. |
