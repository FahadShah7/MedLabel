"""Production answer-quality monitoring beyond request counts.

A sample of /answer responses is graded by the LLM judge (Gemini Decision 1) for
faithfulness to the retrieved abstracts, and a falling average raises an alert.
"""
import threading
from collections import deque

import numpy as np

QUALITY_ALERT = 0.6
QUALITY_MIN_SAMPLES = 5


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
