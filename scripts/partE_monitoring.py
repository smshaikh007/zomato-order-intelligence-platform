"""Part E: send 200 simulated requests through the API, report latency percentiles and sample log lines.

Run:  PYTHONPATH=. python scripts/partE_monitoring.py
"""
from __future__ import annotations

import json

import pandas as pd
from fastapi.testclient import TestClient

from app.main import STATE, app
from mlops.monitoring import LOG_FILE
from src import config
from src.features import RAW_INPUT_COLUMNS
from tests.api_checks import to_payload


def simulate(n: int = 200) -> dict:
    if LOG_FILE.exists():
        LOG_FILE.unlink()  # fresh log for this run
    rows = pd.read_csv(config.TEST).dropna(subset=RAW_INPUT_COLUMNS).head(n // 2)
    with TestClient(app) as client:
        for _, row in rows.iterrows():
            payload = to_payload(row)
            assert client.post("/predict/eta", json=payload).status_code == 200
            assert client.post("/predict/cancel-risk", json=payload).status_code == 200
        snap = STATE["monitor"].snapshot()
    lines = LOG_FILE.read_text(encoding="utf-8").splitlines()
    return {"snapshot": snap, "sample_lines": lines[:20], "n_lines": len(lines)}


def main() -> None:
    out = simulate()
    s = out["snapshot"]
    print(f"requests logged: {out['n_lines']} | total_predictions={s['total_predictions']} total_errors={s['total_errors']} "
          f"| cancel flag-rate gauge (last 100) = {s['cancel_flag_rate_last_100']:.2f}")
    print(f"latency ms: P50={s['latency_ms']['p50']:.3f} P95={s['latency_ms']['p95']:.3f} P99={s['latency_ms']['p99']:.3f}")
    print("20 sample log lines:")
    for line in out["sample_lines"]:
        print(line)
    json.dumps(out)  # serialisable check


if __name__ == "__main__":
    main()
