"""Structured prediction logging and in-process metrics (counter, gauge, latency distribution).

Each prediction writes one JSON line to logs/predictions.jsonl with timestamp, model version, endpoint,
prediction, confidence and latency - never the raw request body, personal data or any key.
"""
from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src import config

LOG_FILE = config.LOGS_DIR / "predictions.jsonl"


class Monitor:
    def __init__(self, log_file: Path = LOG_FILE) -> None:
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.total_predictions = 0                 # counter
        self.total_errors = 0                      # counter
        self.recent_flags: deque[int] = deque(maxlen=100)  # feeds the gauge
        self.latencies_ms: list[float] = []        # latency distribution

    def record(self, endpoint: str, model_version: str, prediction, confidence, latency_ms: float) -> None:
        line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": model_version,
                "endpoint": endpoint, "prediction": prediction, "confidence": confidence, "latency_ms": round(latency_ms, 3)}
        with self._lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if endpoint == "/predict/cancel-risk":
                self.recent_flags.append(int(prediction["flag"]))
            with open(self.log_file, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    @property
    def flag_rate_gauge(self) -> float:
        """Share of the last 100 cancel-risk predictions that were flagged."""
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self) -> dict:
        if not self.latencies_ms:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        p = np.percentile(self.latencies_ms, [50, 95, 99])
        return {"p50": float(p[0]), "p95": float(p[1]), "p99": float(p[2])}

    def snapshot(self) -> dict:
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "cancel_flag_rate_last_100": self.flag_rate_gauge, "latency_ms": self.latency_percentiles()}
