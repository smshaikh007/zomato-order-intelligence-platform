"""Part E: run the verification commands and paste their output into docs/verification_log.md.

Run:  PYTHONPATH=. python scripts/partE_verification_log.py
Docker evidence is read from logs/docker_evidence.txt (captured by hand from the docker build/run session).
"""
from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from src import config

OUT = config.DOCS_DIR / "verification_log.md"
CONSTANT_COPY = config.LOGS_DIR / "train_constant_feature.csv"
DOCKER_EVIDENCE = config.LOGS_DIR / "docker_evidence.txt"


# Library noise that depends on cache state, not on our code: model-loading progress bars and the
# Hugging Face Hub notice about anonymous downloads. Dropped so the log shows only the program's output.
NOISE_MARKERS = ("Loading weights:", "unauthenticated requests to the HF Hub")


def run(cmd: list[str]) -> tuple[str, int]:
    env = {**os.environ, "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8",
           "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1"}
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env)
    lines = (proc.stdout + proc.stderr).replace("\r", "\n").splitlines()
    kept = [ln for ln in lines if ln.strip() and not any(m in ln for m in NOISE_MARKERS)]
    return "\n".join(kept).strip(), proc.returncode


def block(title: str, shown_cmd: str, output: str, code: int) -> str:
    return f"\n## {title}\n\n```text\n$ {shown_cmd}\n{output}\n[exit status: {code}]\n```\n"


def main() -> None:
    config.LOGS_DIR.mkdir(exist_ok=True)
    py = sys.executable
    parts = [f"# Verification log\n\nGenerated {datetime.now():%Y-%m-%d %H:%M} by `scripts/partE_verification_log.py`; every block is the "
             "console output of the command shown (run from the repository root with `PYTHONPATH=.`); only library "
             "model-loading progress bars and the Hugging Face anonymous-download notice are removed.\n"]

    out, code = run([py, "tests/api_checks.py"])
    parts.append(block("1. API checks (tests/api_checks.py)", "PYTHONPATH=. python tests/api_checks.py", out, code))
    assert code == 0, out

    out, code = run([py, "-m", "mlops.pipeline_gates"])
    parts.append(block("2a. Release gates - passing run", "PYTHONPATH=. python -m mlops.pipeline_gates", out, code))

    bad = pd.read_csv(config.TRAIN)
    bad["distance_km"] = 5.0  # deliberately constant feature column
    bad.to_csv(CONSTANT_COPY, index=False)
    out, code = run([py, "-m", "mlops.pipeline_gates", "--train", str(CONSTANT_COPY).replace("\\", "/")])
    parts.append(block("2b. Release gates - deliberately failing run (distance_km set constant in a copy of train.csv)",
                       f"PYTHONPATH=. python -m mlops.pipeline_gates --train {CONSTANT_COPY.as_posix()}", out, code))
    parts.append("\nThe 5 percent minority-share floor is a command-line option because cancellation is naturally rare: a different "
                 "market or a lower base rate could legitimately fall below 5 percent, and blocking release then would punish reality "
                 "rather than a data defect.\n")

    out, code = run([py, "scripts/partE_monitoring.py"])
    parts.append(block("3. Monitoring - 200 simulated requests, latency percentiles and 20 log lines",
                       "PYTHONPATH=. python scripts/partE_monitoring.py", out, code))
    parts.append("\nP99 matters more than the average because it is what the slowest customers actually wait; averages hide tail spikes.\n")

    parts.append("\n## 4. Docker\n")
    if DOCKER_EVIDENCE.exists():
        parts.append("```text\n" + DOCKER_EVIDENCE.read_text(encoding="utf-8").strip() + "\n```\n")
    else:
        parts.append("Docker evidence not captured yet.\n")
    OUT.write_text("".join(parts), encoding="utf-8")
    print(f"[E] verification log written to {OUT}")


if __name__ == "__main__":
    main()
