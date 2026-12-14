# Architecture decision records

## ADR-001 - One feature function inside every saved pipeline

- **Context.** ETA and cancellation-risk models are trained offline and served online. If the API re-implements feature logic,
  training and serving drift apart silently (training-serving skew), and statistics such as restaurant frequency counts could be
  recomputed from request data.
- **Decision.** `src/features.py::build_features(df, freq_counts)` is the first step of both pipelines as
  `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`. The API passes raw request rows to the unpickled pipeline.
- **Consequence.** One code path; `tests/api_checks.py` proves API = offline to 1e-9. The pipeline needs `data/restaurants.csv`
  at serving time (copied into the image), and any change to `build_features` requires retraining both models.

## ADR-002 - Exclude prep_time_min, keep rider_load

- **Context.** The estimate is shown when the order is placed. `prep_time_min` is the actual kitchen time, only known once the
  food is ready; `rider_load` is dispatch-system state available at that moment.
- **Decision.** Exclude `prep_time_min` (use the restaurant's `avg_prep_min` as the order-time proxy); keep `rider_load`. The same
  decision applies to the cancellation model; `refund_issued` and `delivery_time_min` are excluded there as post-outcome leaks.
- **Consequence.** Slightly higher ETA error than a model that "cheats" with actual prep time, but the offline metric matches what
  customers will experience. `prep_time_min` is still monitored for drift as a data input.

## ADR-003 - Cancellation threshold chosen by business cost, not by F1 or 0.5

- **Context.** A missed cancellation costs INR 120 (wasted dispatch); a needless confirmation costs INR 15.
- **Decision.** Sweep thresholds 0.05-0.95 on training out-of-fold probabilities and choose the minimum expected cost per 1,000
  orders; save it in `models/cancel_threshold.json`; never tune on the test set.
- **Consequence.** A low threshold that flags many orders - cheap calls instead of expensive misses. If the cost ratio changes,
  the threshold must be re-derived (the sweep is one function call).

## ADR-004 - Local open-source LLM with a deterministic stub behind one interface

- **Context.** No paid APIs; the assistant must work offline and be reproducible; a 0.5B model is weak at strict JSON.
- **Decision.** `app/llm.py` exposes `get_backend()` returning Qwen2.5-0.5B-Instruct (greedy decoding) or a stub
  (`ZOMATO_LLM=stub`). Retrieval-threshold refusals and guardrails run before generation, so the model is never the only line of
  defence. The judge falls back per dimension to an overlap scorer when the model's JSON is unparsable, and says so.
- **Consequence.** Deterministic, free, offline. Answer quality is bounded by a small model; the interface lets a stronger model be
  swapped in without touching callers.

## ADR-005 - Prediction logs hold no identifiers

- **Context.** Logs are copied widely (dashboards, support tooling) and retained longer than transactional data.
- **Decision.** The API never accepts `customer_id`/`order_id`; logs contain timestamp, model version, endpoint, prediction,
  confidence and latency only; `logs/` is git-ignored.
- **Consequence.** Monitoring and drift work on aggregates; per-order forensics need a join through a separate, access-controlled
  system (keyed-hash pseudonym if ever required).

# Risk register

| # | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | Input drift (e.g. monsoon: heavy rain, longer trips) degrades ETA | High (seasonal) | Medium | PSI/KS weekly; retraining rule in Part E; release gates | ML engineer |
| R2 | Cost assumptions (INR 120 / 15) become stale | Medium | Medium | Threshold re-derived from the sweep when finance updates costs | Product owner |
| R3 | Prompt injection bypasses keyword guard | Medium | High | Two-level guard, threshold refusal, output guard, no tool access for the LLM | ML engineer |
| R4 | Assistant states a wrong policy (hallucination) | Medium | High | Answer only from retrieved context, similarity threshold, judge monitoring, human escalation | Support lead |
| R5 | Unequal flag rates across cities | Low-Medium | Medium | Monthly per-city TPR/selection review; per-city thresholds if gaps persist | Responsible-AI reviewer |
| R6 | Loading a tampered model file | Low | High | SHA-256 recorded in reports; load only from the release registry | Platform team |
| R7 | PII in ticket text reaching logs or answers | Medium | High | No request bodies logged; output guard masks emails, phones, cards | Platform team |
