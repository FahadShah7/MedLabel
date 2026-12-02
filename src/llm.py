"""Gemini models for MedLabel.

Two ways to get a yes / no / maybe answer from Gemini:
- Gemini Decision 1 (Decisions API): scores the three options and returns calibrated
  probabilities. It generates no text, so it has no temperature.
- Generative Gemini models (generate_content): return JSON with a label, a self-reported
  confidence and a short rationale. These accept temperature and top_p.
"""
import json
import os
import time

LABELS = ("yes", "no", "maybe")
DECISION_MODEL = "gemini-decision-1"
GENERATIVE_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash")
# gemini-3.8-flash allows only 20 requests a day on the free tier, too few for a 50-question sweep
EVAL_GENERATIVE_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
DEFAULT_GENERATIVE_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768

LABEL_CRITERIA = {
    "yes": "The study's findings support the statement in the question.",
    "no": "The study's findings contradict the statement or find no effect.",
    "maybe": "The findings are mixed, inconclusive, or only partly support the statement.",
}

# Each prompt variant is used by both model types so they can be compared on equal terms.
PROMPTS = {
    "plain": {
        "system": None,
        "instructions": "Answer this research question with yes, no or maybe: {question}",
        "criteria": False,
    },
    "criteria": {
        "system": None,
        "instructions": (
            "Based on the study abstract, what is the answer to this research question: "
            "{question}"
        ),
        "criteria": True,
    },
    "expert": {
        "system": (
            "You are an expert biomedical reviewer. Judge only what the study's own results "
            "and conclusion show. Do not use outside knowledge. Use 'maybe' only when the "
            "evidence is genuinely mixed or inconclusive."
        ),
        "instructions": (
            "As an expert reviewer reading only this abstract, what does the evidence say about "
            "this research question: {question}"
        ),
        "criteria": True,
    },
}

PROMPTS["fewshot"] = {**PROMPTS["criteria"], "examples": True}
PROMPT_IDS = tuple(PROMPTS)  # used by the API and by evaluation sweeps

# One worked example per label, all from the training split, so no test answer leaks in.
FEWSHOT_EXAMPLES = [
    {
        "question": "Does oxybutynin hydrochloride cause arrhythmia in children with bladder "
        "dysfunction?",
        "abstract": "In this study, we have determined that the QT interval changes significantly "
        "depending on the use of oxybutynin. The QT changes increased cardiac arrhythmia in "
        "children.",
        "label": "yes",
        "why": "The study directly reports the effect in question.",
    },
    {
        "question": "Can 'high-risk' human papillomaviruses (HPVs) be detected in human breast "
        "milk?",
        "abstract": "We evaluated HPV infection in breast milk from 21 HPV-positive and 11 "
        "HPV-negative mothers. Of the 32 milk specimens, no 'high-risk' HPV DNA was detected.",
        "label": "no",
        "why": "The study looked for the effect and did not find it.",
    },
    {
        "question": "Is a specialised training of phonological awareness indicated in every "
        "preschool child?",
        "abstract": "In the whole group only a slight difference was found between both training "
        "modalities. However, children with a history of hearing loss profited most from the "
        "specialized training program.",
        "label": "maybe",
        "why": "The benefit holds only for a subgroup, so the evidence is partial.",
    },
]

JUDGE_LEVELS = [
    "Unfaithful: the rationale contradicts the abstract or invents findings.",
    "Weak: the rationale is vague or only loosely tied to the abstract.",
    "Mostly faithful: the rationale is supported by the abstract with minor gaps.",
    "Faithful: every claim in the rationale is directly supported by the abstract.",
]

_RETRYABLE = ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE")


class GeminiNotConfigured(RuntimeError):
    pass


def get_client():
    """Create a Gemini client from GEMINI_API_KEY. The Decisions API is only on v1beta."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise GeminiNotConfigured("Set GEMINI_API_KEY to use Gemini models.")
    from google import genai

    return genai.Client(api_key=key, http_options={"api_version": "v1beta"})


def _with_retry(fn, attempts: int = 6):
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # the SDK raises different classes per API surface
            if i == attempts - 1 or not any(code in str(exc) for code in _RETRYABLE):
                raise
            time.sleep(min(2**i * 5, 65))


def _get(obj, name):
    return obj[name] if isinstance(obj, dict) else getattr(obj, name)


def examples_text() -> str:
    blocks = [
        f"Question: {ex['question']}\nAbstract: {ex['abstract']}\n"
        f"Answer: {ex['label']} ({ex['why']})"
        for ex in FEWSHOT_EXAMPLES
    ]
    return "Worked examples:\n\n" + "\n\n".join(blocks)


def build_prompt(prompt_id: str, question: str) -> tuple[str | None, str]:
    p = PROMPTS[prompt_id]
    instructions = p["instructions"].format(question=question)
    if p.get("examples"):
        instructions = f"{examples_text()}\n\nNow the real question.\n{instructions}"
    return p["system"], instructions


def decide(client, question: str, context: str, prompt_id: str = "criteria") -> dict:
    """Ask Gemini Decision 1 to choose yes, no or maybe for one question."""
    system, instructions = build_prompt(prompt_id, question)
    if system:
        instructions = f"{system}\n\n{instructions}"
    use_criteria = PROMPTS[prompt_id]["criteria"]
    criteria = {lbl: (LABEL_CRITERIA[lbl] if use_criteria else "") for lbl in LABELS}
    start = time.perf_counter()
    result = _with_retry(
        lambda: client.decisions.create(
            model=DECISION_MODEL,
            input=f"Study abstract:\n{context}" if context else "No abstract was provided.",
            questions={
                "answer": {"type": "choice", "instructions": instructions, "criteria": criteria}
            },
        )
    )
    latency_ms = (time.perf_counter() - start) * 1000
    answer = _get(result.answers, "answer")
    probs = {str(k): float(v) for k, v in dict(_get(answer, "probabilities")).items()}
    usage = _get(result, "usage")
    return {
        "label": str(_get(answer, "choice")),
        "confidence": float(_get(answer, "confidence")),
        "probabilities": probs,
        "rationale": None,
        "latency_ms": latency_ms,
        "input_tokens": int(_get(usage, "total_input_tokens") or 0),
        "output_tokens": 0,
    }


def generate(
    client,
    question: str,
    context: str,
    model: str = DEFAULT_GENERATIVE_MODEL,
    prompt_id: str = "criteria",
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_output_tokens: int = 512,
) -> dict:
    """Ask a generative Gemini model for a label, a confidence and a short rationale."""
    from google.genai import types

    system, instructions = build_prompt(prompt_id, question)
    parts = [instructions]
    if PROMPTS[prompt_id]["criteria"]:
        parts.append("\n".join(f"- {lbl}: {desc}" for lbl, desc in LABEL_CRITERIA.items()))
    parts.append(f"Study abstract:\n{context}" if context else "No abstract was provided.")
    parts.append("Reply with the label, your confidence from 0 to 1, and a one-sentence rationale.")

    schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": list(LABELS)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "rationale": {"type": "string"},
        },
        "required": ["label", "confidence", "rationale"],
    }
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        top_p=top_p,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json",
        response_json_schema=schema,
    )
    start = time.perf_counter()
    response = _with_retry(
        lambda: client.models.generate_content(
            model=model, contents="\n\n".join(parts), config=config
        )
    )
    latency_ms = (time.perf_counter() - start) * 1000
    usage = response.usage_metadata
    out = {
        "label": None,
        "confidence": None,
        "probabilities": None,
        "rationale": None,
        "latency_ms": latency_ms,
        "input_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
        "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
    }
    try:
        data = json.loads(response.text)
        label = str(data["label"]).strip().lower()
        if label in LABELS:
            out["label"] = label
            out["confidence"] = min(max(float(data.get("confidence", 0.0)), 0.0), 1.0)
            out["rationale"] = str(data.get("rationale", "")).strip()
    except (TypeError, ValueError, KeyError):
        pass  # counted as an invalid output by the caller
    return out


def embed(
    client,
    texts: list[str],
    task_type: str = "RETRIEVAL_QUERY",
    batch_size: int = 100,
    tokens_per_minute: int | None = None,
) -> list[list[float]]:
    """Gemini embeddings. Use RETRIEVAL_DOCUMENT for abstracts and RETRIEVAL_QUERY for questions.

    tokens_per_minute paces the batches; the free tier allows 30,000 embedding tokens a minute.
    """
    from google.genai import types

    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBEDDING_DIM)
    vectors = []
    sent_tokens, started = 0, time.monotonic()
    for start in range(0, len(texts), batch_size):  # the API takes at most 100 texts per request
        batch = texts[start : start + batch_size]
        if tokens_per_minute:
            sent_tokens += sum(len(t) for t in batch) // 3  # rough, errs towards more tokens
            due = sent_tokens / tokens_per_minute * 60
            time.sleep(max(0.0, due - (time.monotonic() - started)))
        result = _with_retry(
            lambda: client.models.embed_content(
                model=EMBEDDING_MODEL, contents=batch, config=config
            )
        )
        if len(result.embeddings) != len(batch):  # some models merge a list into one embedding
            raise RuntimeError(
                f"{EMBEDDING_MODEL} returned {len(result.embeddings)} embeddings for "
                f"{len(batch)} texts"
            )
        vectors += [list(e.values) for e in result.embeddings]
    return vectors


def judge_rationale(client, context: str, rationale: str) -> dict:
    """LLM-as-a-judge: Gemini Decision 1 rates how faithful a rationale is to the abstract."""
    result = _with_retry(
        lambda: client.decisions.create(
            model=DECISION_MODEL,
            input=f"Study abstract:\n{context}\n\nRationale to grade:\n{rationale}",
            questions={
                "faithfulness": {
                    "type": "score",
                    "instructions": "How faithful is the rationale to the study abstract?",
                    "criteria": JUDGE_LEVELS,
                }
            },
        )
    )
    answer = _get(result.answers, "faithfulness")
    max_level = len(JUDGE_LEVELS) - 1
    return {
        "score": float(_get(answer, "score")) / max_level,
        "confidence": float(_get(answer, "confidence")),
    }
