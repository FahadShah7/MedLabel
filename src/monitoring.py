"""Production monitoring beyond request counts: input drift and answer quality.

Drift compares the most recent questions with the training questions on three signals:
- question length (words), as a population stability index (PSI) over training quantile bins;
- out-of-vocabulary rate: the share of question words the TF-IDF model has never seen;
- the TF-IDF model's predicted label mix, as a PSI against its predictions on training data.

Quality: a sample of /answer responses is graded by the LLM judge (Gemini Decision 1) for
faithfulness to the retrieved abstracts, and a falling average raises an alert.
"""
import re
import threading
from collections import deque

import numpy as np

PSI_WARN, PSI_DRIFT = 0.1, 0.25  # common rule of thumb for the population stability index
OOV_DRIFT = 0.15  # absolute rise in the out-of-vocabulary rate
MIN_SAMPLES = 30
QUALITY_ALERT = 0.6
QUALITY_MIN_SAMPLES = 5


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    """Population stability index between two distributions over the same bins."""
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def level(value: float, warn: float, drift: float) -> str:
    return "drift" if value > drift else "warning" if value > warn else "ok"


class DriftMonitor:
    def __init__(
        self,
        reference_questions: list[str],
        reference_labels: list[str],
        vocabulary,
        labels: list[str],
        window: int = 500,
    ):
        self.vocabulary = vocabulary
        self.labels = list(labels)
        ref_lengths = np.array([len(words(q)) for q in reference_questions])
        self.length_edges = np.unique(np.quantile(ref_lengths, [0.2, 0.4, 0.6, 0.8]))
        self.ref_length_dist = self._length_hist(ref_lengths)
        self.ref_oov = float(np.mean([self.oov_rate(q) for q in reference_questions]))
        self.ref_label_dist = self._label_hist(reference_labels)
        self.lengths: deque = deque(maxlen=window)
        self.oov: deque = deque(maxlen=window)
        self.predicted: deque = deque(maxlen=window)
        self.lock = threading.Lock()

    def _length_hist(self, lengths) -> np.ndarray:
        bins = np.searchsorted(self.length_edges, np.asarray(lengths), side="right")
        return np.bincount(bins, minlength=len(self.length_edges) + 1).astype(float)

    def _label_hist(self, labels) -> np.ndarray:
        return np.array([sum(1 for x in labels if x == lbl) for lbl in self.labels], float)

    def oov_rate(self, question: str) -> float:
        tokens = words(question)
        if not tokens:
            return 0.0
        return sum(t not in self.vocabulary for t in tokens) / len(tokens)

    def observe(self, question: str, predicted_label: str | None = None):
        with self.lock:
            self.lengths.append(len(words(question)))
            self.oov.append(self.oov_rate(question))
            if predicted_label is not None:
                self.predicted.append(predicted_label)

    def report(self) -> dict:
        with self.lock:
            lengths, oov, predicted = list(self.lengths), list(self.oov), list(self.predicted)
        checks = {}
        if len(lengths) >= MIN_SAMPLES:
            value = psi(self.ref_length_dist, self._length_hist(lengths))
            checks["question_length_psi"] = {
                "value": round(value, 4),
                "status": level(value, PSI_WARN, PSI_DRIFT),
            }
            rise = float(np.mean(oov)) - self.ref_oov
            checks["out_of_vocabulary_rate"] = {
                "value": round(float(np.mean(oov)), 4),
                "reference": round(self.ref_oov, 4),
                "status": level(rise, OOV_DRIFT / 2, OOV_DRIFT),
            }
        if len(predicted) >= MIN_SAMPLES:
            live = self._label_hist(predicted)
            value = psi(self.ref_label_dist, live)
            checks["predicted_label_psi"] = {
                "value": round(value, 4),
                "status": level(value, PSI_WARN, PSI_DRIFT),
                "live_mix": {k: round(v, 3) for k, v in zip(self.labels, live / live.sum())},
                "reference_mix": {
                    k: round(v, 3)
                    for k, v in zip(self.labels, self.ref_label_dist / self.ref_label_dist.sum())
                },
            }
        statuses = [c["status"] for c in checks.values()]
        if not checks:
            status = "insufficient_data"
        elif "drift" in statuses:
            status = "drift"
        elif "warning" in statuses:
            status = "warning"
        else:
            status = "ok"
        return {
            "status": status,
            "window_size": len(lengths),
            "min_samples": MIN_SAMPLES,
            "checks": checks,
        }


class QualityMonitor:
    """Rolling LLM-judge faithfulness scores for sampled /answer responses."""

    def __init__(self, window: int = 200):
        self.scores: deque = deque(maxlen=window)
        self.failures = 0
        self.lock = threading.Lock()

    def record(self, score: float):
        with self.lock:
            self.scores.append(float(score))

    def record_failure(self):
        with self.lock:
            self.failures += 1

    def report(self) -> dict:
        with self.lock:
            scores, failures = list(self.scores), self.failures
        mean = float(np.mean(scores)) if scores else None
        return {
            "judged": len(scores),
            "judge_failures": failures,
            "mean_faithfulness": round(mean, 4) if mean is not None else None,
            "alert": bool(
                mean is not None and len(scores) >= QUALITY_MIN_SAMPLES and mean < QUALITY_ALERT
            ),
        }
