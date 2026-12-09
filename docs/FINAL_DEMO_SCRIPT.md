# Final presentation speaking notes (10–12 minutes)

Use with `docs/MLOps_Final.pptx`. Wake `https://medlabel.onrender.com/health` one minute before the live demo.

## 0:00–1:00 — Problem & solution (slides 1–2)

MedLabel answers biomedical research questions with **yes / no / maybe** from PubMed evidence. We use PubMedQA (1,000 expert labels), a stratified 80/20 split, and **macro-F1** as the primary metric.

## 1:00–2:30 — Pipeline (slide 3)

Walk data → train → LLM eval → embeddings → FastAPI → Docker → CI → Render. Emphasize that training is offline; serving loads the artifact once at startup.

## 2:30–4:00 — MLflow classical + focus (slides 4–5)

Show the MLflow UI:
- classical: 11 runs, then a 5-fold CV grid search (`medlabel-tuning`) lifts the champion from 0.403 to 0.428 macro-F1 (C=3, picked by CV only)
- Gemini Decision 1 plain prompt ≈ 0.613, best calibration (0.043)
- generative model explains answers; LLM judge ≈ 0.87 faithfulness

## 4:00–5:00 — Retrieval (slide 6)

Semantic search finds the right abstract 99.5% of the time vs 95% for BM25. Without the own abstract, accuracy collapses: related papers are not the answer.

## 5:00–6:30 — Docker / CI / deploy (slide 7)

Point to green Actions on the latest tag, GHCR image tags, Render live URL, RUNBOOK rollback.

## 6:30–8:00 — Live demo (slide 10 checklist)

1. `/health`
2. `/predict` and `/explain` with `"retrieval":"semantic"`
3. `/decide` then `/answer` on the same question
4. `/stats` (request count, latency, `answer_quality`)
5. Note `needs_review` if confidence is low

## 8:00–9:30 — Monitoring + trade-off (slides 8–9)

Explain `/stats`, the sampled LLM judge, and why Decision 1 was chosen over generative as the primary answerer.

## 9:30–11:00 — Focus beyond baseline + Q&A buffer

Few-shot prompt, confidence routing, semantic/hybrid search, cross-validated tuning of the classical model, production answer-quality monitoring. Leave 1–2 minutes for questions.
