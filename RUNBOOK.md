# MedLabel Runbook

How to deploy, check, redeploy and roll back the MedLabel API.

## Where it runs

| Item | Value |
|---|---|
| Platform | Render web service `medlabel` (Docker runtime, free plan), defined in `render.yaml` |
| Source | `main` branch of this repository, built from `Dockerfile` |
| Images | Every push to `main` is also pushed by CI to `ghcr.io/fahadshah7/medlabel` as `sha-<commit>` and `latest`; release tags are pushed as `v1.0-milestone1`, `v2.0-milestone2` and `v3.0-final` (the current release) |
| Secrets | `GEMINI_API_KEY`, set in the Render dashboard (Environment tab). Never committed. |
| Health | `GET /health` (Render health check and Docker `HEALTHCHECK`) |
| Monitoring | `GET /stats` (request count, error count, average latency, per-endpoint latency, predicted label counts, drift status, answer quality), `GET /drift`, and the Render Logs tab (one JSON line per request, plus `drift_alert` and `quality_alert` lines) |
| Live URL | https://medlabel.onrender.com |

## First deployment

The live service was created as a **Web Service** from the public repository URL:

1. On [Render](https://render.com), choose **New > Web Service > Public Git Repository** and enter `https://github.com/FahadShah7/MedLabel`.
2. Set Language **Docker**, Branch **main**, Instance type **Free**, Health Check Path **/health**.
3. Add the environment variable `GEMINI_API_KEY`. Without it, `/predict` and `/explain` (BM25) still work, and `/decide`, `/answer` and semantic search return 503.
4. Click **Deploy web service**, wait for **Live**, then run the checks below.

Alternatively, **New > Blueprint** with the repository connected through Render's GitHub app reads `render.yaml` and sets up the same service with auto-deploy.

## Checking a deployment

```bash
URL=https://medlabel.onrender.com   # replace with the service URL
curl $URL/health
curl -X POST $URL/predict -H "Content-Type: application/json" \
  -d '{"question": "Does aspirin reduce the risk of heart attack?"}'
curl $URL/stats
```

`/health` must return `"status": "ok"` and `"model_loaded": true`. The free plan sleeps after 15 minutes without traffic, so the first request can take about a minute.

## Redeploying

- **Normal path:** merge a pull request into `main` and wait for CI (lint, tests, Docker build) to pass. Then Render dashboard > `medlabel` > **Manual Deploy > Deploy latest commit**. The service is built from a public repository URL, so Render is not notified of pushes and does not auto-deploy.
- **From a script or CI:** copy the **Deploy Hook** URL from Settings > Build & Deploy and call `curl -X POST <deploy-hook-url>`. Keep the URL secret.
- **Change config only** (for example, rotate `GEMINI_API_KEY`): edit it in the Environment tab and save. Render restarts the service with the same image.

## Rolling back

Use the first option that applies.

1. **Render rollback (fastest).** Dashboard > `medlabel` > **Events**, find the last good deploy and click **Rollback**. This redeploys that exact earlier build. Don't use Deploy latest commit again until `main` is fixed.
2. **Run a previous Docker image tag.** Every commit on `main` has an image in GHCR:
   ```bash
   docker pull ghcr.io/fahadshah7/medlabel:v1.0-milestone1   # or :sha-<commit>
   docker run -d -p 8000:8000 --name medlabel ghcr.io/fahadshah7/medlabel:v1.0-milestone1
   ```
   On Render, the same tag can be deployed by creating a service of type **Existing Image** with that image URL.
3. **Revert the code.** `git revert <bad-commit>`, open a pull request and merge it. Once CI passes, ship the fix with **Manual Deploy > Deploy latest commit**.
4. **Roll back only the model.** Both model versions are in the image. Set the environment variable `MODEL_PATH=models/medlabel_v1.joblib` in Render and save; the service restarts on the older model.

After any rollback, run the checks in "Checking a deployment" and confirm `/health` shows the expected `model_version`.

## Responding to monitoring alerts

| Alert | What it means | What to do |
|---|---|---|
| `/drift` status `drift`, log line `drift_alert` | Recent questions differ from the training questions: longer or shorter, many words the model has never seen, or a very different predicted label mix | Read the `checks` in `/drift` to see which signal moved. Off-topic traffic: no model change, consider rejecting non-biomedical questions. A real new topic: add labeled examples, rerun `make data train`, compare in MLflow and deploy the new model. |
| `/stats` `answer_quality.alert: true`, log line `quality_alert` | The LLM judge rates recent `/answer` rationales below 0.6 for faithfulness | Check which retrieval method clients use (semantic or hybrid retrieves related but different studies), check the Gemini model in use, and rerun `make eval` to compare against the logged runs. Set `JUDGE_SAMPLE_RATE=0` to pause grading if quota runs short. |
| `/stats` `answer_quality.judge_failures` rising | Judge calls are failing (quota or Gemini errors) | Check the Gemini quota in Google AI Studio; grading resumes on its own. |

Monitoring windows are in memory, so a restart or redeploy resets them; alerts need 30 questions (drift) or 5 graded answers (quality) before they can fire.

## Common problems

| Symptom | Likely cause | Fix |
|---|---|---|
| Deploy fails at startup with `Model artifact not found` | `MODEL_PATH` points to a file not in the image | Unset `MODEL_PATH` or point it at `models/medlabel_v2.joblib` |
| `/decide` or `/answer` returns 503 | `GEMINI_API_KEY` not set | Add it in the Environment tab |
| `/decide` or `/answer` returns 502 | Gemini API error or quota exhausted | Check Render logs; retry later or check quota in Google AI Studio |
| `/health` shows `corpus_size: 50` | PubMedQA download failed during the image build | Redeploy; the build logs show `PubMedQA download failed` |
| First request takes about a minute | Free plan was asleep | Expected; call `/health` once before a demo |
