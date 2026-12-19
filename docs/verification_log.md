# Verification log

Generated 2026-12-19 15:09 by `scripts/partE_verification_log.py`; every block is the console output of the command shown (run from the repository root with `PYTHONPATH=.`); only library model-loading progress bars and the Hugging Face anonymous-download notice are removed.

## 1. API checks (tests/api_checks.py)

```text
$ PYTHONPATH=. python tests/api_checks.py
GET  /                      -> 200
GET  /health                -> 200
GET  /info                  -> 200
POST /predict/eta           -> 200 {'eta_minutes': 57.14592871878704, 'model_version': 'eta-1.0.0'}
POST /predict/cancel-risk   -> 200 {'cancel_probability': 0.43240152005806015, 'flag': 0, 'threshold': 0.54, 'model_version': 'cancel-1.0.0'}
POST /support/ask (policy)    -> 200 refused=False sources=['ZPOL-RF-02', 'ZPOL-RP-07', 'ZPOL-RF-03']
POST /predict/eta           items=0 -> 422 (validation error, as expected)
POST /predict/cancel-risk   items=0 -> 422 (validation error, as expected)
order 100376: ETA api=50.096516 offline=50.096516 | P(cancel) api=0.05919048 offline=0.05919048
order 105045: ETA api=59.003823 offline=59.003823 | P(cancel) api=0.43468586 offline=0.43468586
order 105272: ETA api=57.599602 offline=57.599602 | P(cancel) api=0.22032345 offline=0.22032345
order 104708: ETA api=37.472175 offline=37.472175 | P(cancel) api=0.12660372 offline=0.12660372
order 101619: ETA api=58.165309 offline=58.165309 | P(cancel) api=0.74849682 offline=0.74849682
max |API - offline|: ETA 0.00e+00, cancel probability 0.00e+00 (both < 1e-9)
POST /support/ask (injection) -> 200 refused=True guardrails={'harmful_content': 'none', 'harm_action': 'allow', 'injection_level1': True, 'injection_level2': False, 'injection_blocked': True}
ALL API CHECKS PASSED
[exit status: 0]
```

## 2a. Release gates - passing run

```text
$ PYTHONPATH=. python -m mlops.pipeline_gates
[PASS] data-quality gate
    PASS: no missing values after the pipeline's imputation
    PASS: feature count = 18 raw / 34 encoded as expected
    PASS: target cancelled is binary {0, 1}
    PASS: no constant feature
    PASS: minority-class share 0.065 >= 0.05
[PASS] model gate
    PASS: ETA test RMSE 5.581 <= 70% of baseline (10.325)
    PASS: cancel probabilities contain no NaN
    PASS: cancel PR-AUC 0.3028 >= 2 x positive rate (0.1313)
[PASS] output gate
    PASS: cancel-risk labels are only 0 or 1
    PASS: all ETA predictions positive (min 22.07)
ALL GATES PASSED
[exit status: 0]
```

## 2b. Release gates - deliberately failing run (distance_km set constant in a copy of train.csv)

```text
$ PYTHONPATH=. python -m mlops.pipeline_gates --train logs/train_constant_feature.csv
[FAIL] data-quality gate
    PASS: no missing values after the pipeline's imputation
    PASS: feature count = 18 raw / 34 encoded as expected
    PASS: target cancelled is binary {0, 1}
    FAIL: constant feature(s): ['distance_km', 'distance_band']
    PASS: minority-class share 0.065 >= 0.05
[PASS] model gate
    PASS: ETA test RMSE 5.581 <= 70% of baseline (10.325)
    PASS: cancel probabilities contain no NaN
    PASS: cancel PR-AUC 0.3028 >= 2 x positive rate (0.1313)
[PASS] output gate
    PASS: cancel-risk labels are only 0 or 1
    PASS: all ETA predictions positive (min 22.07)
RELEASE BLOCKED: at least one gate failed
[exit status: 1]
```

The 5 percent minority-share floor is a command-line option because cancellation is naturally rare: a different market or a lower base rate could legitimately fall below 5 percent, and blocking release then would punish reality rather than a data defect.

## 3. Monitoring - 200 simulated requests, latency percentiles and 20 log lines

```text
$ PYTHONPATH=. python scripts/partE_monitoring.py
requests logged: 200 | total_predictions=200 total_errors=0 | cancel flag-rate gauge (last 100) = 0.14
latency ms: P50=36.641 P95=70.081 P99=134.423
20 sample log lines:
{"timestamp": "2026-12-19T09:41:46.307+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 50.097}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 271.628}
{"timestamp": "2026-12-19T09:41:46.352+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.05919, "flag": 0}, "confidence": 0.9408, "latency_ms": 35.451}
{"timestamp": "2026-12-19T09:41:46.381+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 59.004}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 18.664}
{"timestamp": "2026-12-19T09:41:46.430+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.43469, "flag": 0}, "confidence": 0.5653, "latency_ms": 41.838}
{"timestamp": "2026-12-19T09:41:46.462+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 57.6}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 17.602}
{"timestamp": "2026-12-19T09:41:46.505+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.22032, "flag": 0}, "confidence": 0.7797, "latency_ms": 35.915}
{"timestamp": "2026-12-19T09:41:46.533+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 37.472}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 17.862}
{"timestamp": "2026-12-19T09:41:46.581+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.1266, "flag": 0}, "confidence": 0.8734, "latency_ms": 40.953}
{"timestamp": "2026-12-19T09:41:46.614+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 58.165}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 23.791}
{"timestamp": "2026-12-19T09:41:46.664+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.7485, "flag": 1}, "confidence": 0.7485, "latency_ms": 42.432}
{"timestamp": "2026-12-19T09:41:46.689+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 50.954}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 17.879}
{"timestamp": "2026-12-19T09:41:46.738+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.10556, "flag": 0}, "confidence": 0.8944, "latency_ms": 39.754}
{"timestamp": "2026-12-19T09:41:46.767+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 77.974}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 17.927}
{"timestamp": "2026-12-19T09:41:46.814+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.44712, "flag": 0}, "confidence": 0.5529, "latency_ms": 38.826}
{"timestamp": "2026-12-19T09:41:46.838+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 37.324}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 17.455}
{"timestamp": "2026-12-19T09:41:46.886+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.23417, "flag": 0}, "confidence": 0.7658, "latency_ms": 36.672}
{"timestamp": "2026-12-19T09:41:46.916+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 58.959}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 19.978}
{"timestamp": "2026-12-19T09:41:46.967+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.44248, "flag": 0}, "confidence": 0.5575, "latency_ms": 46.986}
{"timestamp": "2026-12-19T09:41:47.003+00:00", "model_version": "eta-1.0.0", "endpoint": "/predict/eta", "prediction": {"eta_minutes": 54.642}, "confidence": {"interval_68pct_min": 5.41}, "latency_ms": 19.067}
{"timestamp": "2026-12-19T09:41:47.051+00:00", "model_version": "cancel-1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.31034, "flag": 0}, "confidence": 0.6897, "latency_ms": 38.92}
[exit status: 0]
```

P99 matters more than the average because it is what the slowest customers actually wait; averages hide tail spikes.

## 4. Docker
```text
$ docker build -t zomato-oi .
#3 DONE 0.1s
#4 [internal] load build context
#4 DONE 0.2s
#5 [ 1/11] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
#5 DONE 0.2s
#6 [ 2/11] WORKDIR /app
#7 [ 3/11] COPY requirements.txt .
#8 [ 4/11] RUN pip install --no-cache-dir --retries 10 --timeout 120 --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
#8 DONE 1114.3s
#9 [ 5/11] COPY src/ src/
#9 DONE 3.5s
#10 [ 6/11] COPY app/ app/
#10 DONE 0.4s
#11 [ 7/11] COPY guardrails/ guardrails/
#11 DONE 0.3s
#12 [ 8/11] COPY mlops/ mlops/
#12 DONE 0.3s
#13 [ 9/11] COPY prompts/ prompts/
#13 DONE 0.2s
#14 [10/11] COPY models/ models/
#14 DONE 0.3s
#15 [11/11] COPY data/restaurants.csv data/help_center.json data/
#15 DONE 0.3s
#16 naming to docker.io/library/zomato-oi:latest 0.1s done
#16 DONE 605.0s
[build exit status: 0]

$ docker images zomato-oi
zomato-oi:latest  ca1c26a982f3  3.25GB

$ docker run -d --name zomato-oi-check -p 8000:8000 zomato-oi
b448653a68e0  zomato-oi  Up 55 seconds  0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp

$ curl -s 127.0.0.1:8000/health
{"status":"ok"}

$ curl -s -X POST 127.0.0.1:8000/predict/eta -H "Content-Type: application/json" -d <valid order>
{"eta_minutes":57.14592871878704,"model_version":"eta-1.0.0"}

$ docker logs zomato-oi-check
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     172.17.0.1:49566 - "GET /health HTTP/1.1" 200 OK
INFO:     172.17.0.1:49576 - "GET /health HTTP/1.1" 200 OK
INFO:     172.17.0.1:49586 - "POST /predict/eta HTTP/1.1" 200 OK
INFO:     172.17.0.1:49332 - "GET /health HTTP/1.1" 200 OK
INFO:     172.17.0.1:49334 - "POST /predict/eta HTTP/1.1" 200 OK

Note: /support/ask was not exercised inside the container (not required by the brief). The image contains no Chroma store
(git-ignored) and no pre-downloaded language/embedding models, so the first call would try to download them; the API's
fallback returns the refusal text with refused=true if they are unavailable. The prediction endpoints work fully.
```
