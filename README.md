# Zomato Order Intelligence Platform

A reproducible, production-minded order-intelligence system built on synthetic data (fictional exercise; no real Zomato
data, policy or system is involved). One repository holds the whole pipeline end to end:

| Part | What it builds | Report |
|---|---|---|
| A | Cleaned, audited, split and documented order data | `reports/partA_data_audit.md` |
| B | Delivery-time (ETA) regression, cancellation-risk classifier, PyTorch challenger | `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md` |
| C | Customer segments, abnormal-basket detection, item-based recommender | `reports/partC_customer_intelligence.md` |
| D | Support assistant: ticket triage, retrieval-augmented answers, guardrails, evaluation | `reports/partD_support_assistant.md` |
| E | FastAPI service, release gates, monitoring, drift, fairness, privacy, documentation | `reports/partE_serving_and_responsible_ai.md`, `docs/` |

**Data flow:** Part A writes the clean split -> Part B trains the ETA and cancellation models (threshold chosen by business cost)
and the neural challenger on that split -> Part C uses the cleaned orders, the customer file and the rating panel -> Part D uses the
tickets and the help-centre corpus -> Part E serves the Part B models and the Part D assistant behind one API and wraps them in
gates, monitoring, drift checks and responsible-AI documentation.

## Design principles

1. **Library first, scripts thin.** Logic lives in importable modules (`src/`, `app/`, `guardrails/`, `mlops/`); each
   `scripts/part*.py` only orchestrates and prints the key numbers.
2. **Reports are generated, not typed.** Every number in `reports/` and the model cards is written by code that can be re-run.
3. **One feature path.** `src/features.py::build_features(df, freq_counts)` is the first step of every saved pipeline, so training
   and serving cannot drift apart.
4. **The test set is locked.** Model selection, tuning, early stopping and thresholds use cross-validation, the ETA validation split
   or out-of-fold predictions; the test set is only used for final reporting.
5. **One config, one seed.** Paths, seed 42, business costs and the refusal text live in `src/config.py`.

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore  .gitattributes
data/         generate_data.py and every generated file; train/test(_imputed).csv; oos_questions.json; human_grades.json
src/          config, reporting, cleaning, eda, stats_tests, features, modeling, neural, segmentation, anomaly, recommender
scripts/      partA_*, partB_eta / partB_cancel / partB_neural, partC_*, partD_build_index / partD_support_assistant, partE_*
reports/      one Markdown report per Part (generated)
experiments/  experiment_log.csv (Stage 1 runs; one FINAL row with test metrics)
models/       eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt (+ small json metadata)
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/          main.py (FastAPI), schemas.py, llm.py, retrieval.py, triage.py, rag.py, judge.py, assistant.py
guardrails/   input_guard.py, output_guard.py
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/         predictions.jsonl (runtime only, git-ignored)
chroma_store/ persisted Chroma collection (git-ignored, rebuilt by scripts/partD_build_index.py)
```

## Data dictionary

All data is produced by `python data/generate_data.py` (deterministic, seed 2026).

**orders.csv** (raw, deliberately dirty; 12,400 rows of which 400 are exact duplicates)

| Column | Meaning |
|---|---|
| order_id | Order identifier |
| customer_id | Joins to customers.csv |
| restaurant_id | Joins to restaurants.csv |
| order_ts | Order time, stored as text in two formats (YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM) |
| city | Customer city, with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | Number of items |
| order_value_inr | Basket value in Indian Rupees; some rows stored as text such as `INR 1,240` |
| distance_km | Restaurant-to-customer distance |
| prep_time_min | Kitchen preparation time |
| rider_load | Orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text NA |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | Target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky on purpose) |

**Other files**

| File | Columns and meaning |
|---|---|
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1-3); 240 restaurants |
| customers.csv | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share; 1,800 customers in three hidden behavioural segments (Part C) |
| interactions.csv | user_id, restaurant_id, rating (1-5); separate rating panel (user_id is not customers.csv's customer_id); 19,694 ratings |
| tickets.csv | ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account); 600 tickets |
| help_center.json | 18 policy documents (doc_id, text) |
| golden_set.json | 16 questions with the expected_doc_id that answers each |
| anomaly_truth.csv | order_id of the 120 orders with an injected abnormal basket; used only to score Part C detectors |
| train.csv / test.csv | Part A cleaned 80/20 split (stratified on cancelled, seed 42), with is_value_outlier, missing values kept |
| train_imputed.csv / test_imputed.csv | Same split with train-only median/mode imputation |
| oos_questions.json | 8 out-of-scope questions written for Part D (4 near-domain, 4 far-domain) |
| human_grades.json | My own 1-5 accuracy grades of 8 assistant answers (Part D human-vs-judge comparison) |

## Environment and free-path choices

- **Stack:** Python 3.12 (conda env), CPU only, Windows 11; exact versions pinned in `requirements.txt` (NumPy 2.5.5, pandas 3.1.2,
  scikit-learn 1.10.0, XGBoost 3.4.1, PyTorch 2.15.0 CPU build, transformers 5.27.1, sentence-transformers 6.3.0, ChromaDB 1.5.9).
- **Language model:** local `Qwen/Qwen2.5-0.5B-Instruct` via transformers, greedy decoding (`do_sample=False`), used for triage,
  answers, the level-2 injection classifier and the judge. A deterministic stub with the same interfaces is available with
  `ZOMATO_LLM=stub` (keyword triage, top policy verbatim, overlap-based judge).
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, normalised).
- **Cross-encoder re-ranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Vector store:** ChromaDB in-process, persisted to `chroma_store/` with cosine distance.
- **Docker:** Docker Engine 29 (Docker Desktop); build and run evidence in `docs/verification_log.md`.

## Reproduce everything

Run from the repository root. Linux/macOS: `PYTHONPATH=. python ...`. Windows PowerShell: `$env:PYTHONPATH="."` once, then
`python ...`.

```bash
conda create -n zomato python=3.12 -y && conda activate zomato
pip install -r requirements.txt
```

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `[A] cleaned rows: 11960 (all assertions passed)` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `[B1] FINAL Lasso: test RMSE=5.581 MAE=4.150 R2=0.8568 (baseline 14.750, target <= 10.325)` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `[B2] chosen threshold (train OOF) = 0.54; test cost/1000 = 5474.5 vs 5455.7 at 0.5` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `[B3] test PR-AUC stage2=0.3028 mlp=0.2728; cost/1000 stage2=5474.5 mlp=5963.6` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `[C] recommender RMSE global=1.1751 item-based=1.0055` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `[D] collection 'help_center' count = 18 \| dim = 384 \| max \|norm-1\| = 1.19e-07` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | `[D] triage few-shot: accuracy=0.840 invalid=0.000` (and retrieval: `rerank: HR@3=0.875 MRR=0.863 -> best=rerank`) |
| 9 | `PYTHONPATH=. python -m mlops.pipeline_gates` | `ALL GATES PASSED` |
| 10 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 11 | `PYTHONPATH=. python scripts/partE_responsible_ai.py` | `[E] fairness: DPD=0.0295 EOD=0.1964 selection ratio=0.826` |
| 12 | `PYTHONPATH=. python scripts/partE_model_cards.py` | `[E] model cards written to docs/model_card_eta.md and docs/model_card_cancel_risk.md` |
| 13 | `PYTHONPATH=. python scripts/partE_verification_log.py` | `[E] verification log written to docs\verification_log.md` |

Runtime on a laptop CPU: step 3 about 10 minutes (grid and random search); step 8 about 70 minutes on the first run because the local LLM runs on CPU (about 3 minutes afterwards: greedy outputs are cached in the git-ignored `logs/llm_cache.json`).

## Running the API (for a new engineer)

```bash
PYTHONPATH=. python scripts/partD_build_index.py        # once: rebuild the git-ignored Chroma store
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
# the interactive schema is served at the /docs path on port 8000; or call an endpoint directly (HOST = your machine):
curl -X POST "$HOST:8000/predict/eta" -H "Content-Type: application/json" \
  -d '{"restaurant_id": 17, "order_ts": "2026-03-14 20:15", "city": "Mumbai", "items": 3, "order_value_inr": 640,
       "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "cod", "promo_used": 0}'
```

Endpoints: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.

Docker:

```bash
docker build -t zomato-oi .
docker run --rm -p 8000:8000 zomato-oi
```

Inside the container `/support/ask` has no Chroma store or downloaded models, so it returns the refusal text with
`refused: true` (by design); the prediction endpoints work fully.

**Security:** model files are pickles - never load one from an untrusted source; verify the SHA-256 recorded in the Part B reports.
