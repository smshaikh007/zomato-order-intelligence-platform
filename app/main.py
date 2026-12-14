"""FastAPI service for ETA, cancellation risk and the support assistant.

Run:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
Both saved pipelines start with build_features (FunctionTransformer), so serving uses exactly the
training-time feature code and the training-set restaurant counts pickled inside the pipeline.
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.schemas import AskRequest, AskResponse, CancelRiskResponse, EtaResponse, OrderRequest
from mlops.monitoring import Monitor
from src import config
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLUMNS

LOGGER = logging.getLogger("app")
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load models once at start-up."""
    STATE["eta"] = joblib.load(config.ETA_PIPELINE)
    STATE["cancel"] = joblib.load(config.CANCEL_PIPELINE)
    STATE["threshold"] = float(json.load(open(config.CANCEL_THRESHOLD))["threshold"])
    eta_meta_path = config.MODELS_DIR / "eta_meta.json"
    STATE["eta_meta"] = json.load(open(eta_meta_path)) if eta_meta_path.exists() else {}
    STATE["monitor"] = Monitor()
    yield
    STATE.clear()


app = FastAPI(title="Zomato Order Intelligence API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def count_errors(request: Request, call_next):
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        STATE["monitor"].record_error()
        LOGGER.exception("unhandled error")
        return JSONResponse({"detail": "internal error"}, status_code=500)
    if response.status_code >= 400 and "monitor" in STATE:
        STATE["monitor"].record_error()
    return response


def _frame(order: OrderRequest) -> pd.DataFrame:
    return pd.DataFrame([order.model_dump()])[RAW_INPUT_COLUMNS]


@app.get("/")
def root() -> dict:
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict:
    return {
        "models": {
            "eta": {"name": STATE["eta_meta"].get("model", type(STATE["eta"][-1]).__name__),
                    "version": config.ETA_MODEL_VERSION, "file": str(config.ETA_PIPELINE)},
            "cancel_risk": {"name": type(STATE["cancel"][-1]).__name__, "version": config.CANCEL_MODEL_VERSION,
                            "file": str(config.CANCEL_PIPELINE), "threshold": STATE["threshold"]},
            "assistant": {"version": config.ASSISTANT_VERSION},
        },
        "request_fields": RAW_INPUT_COLUMNS,
        "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        "monitoring": STATE["monitor"].snapshot(),
    }


@app.post("/predict/eta", response_model=EtaResponse)
def predict_eta(order: OrderRequest) -> EtaResponse:
    t0 = time.perf_counter()
    eta = float(STATE["eta"].predict(_frame(order))[0])
    band = STATE["eta_meta"].get("val_residual_std_min")
    STATE["monitor"].record("/predict/eta", config.ETA_MODEL_VERSION, {"eta_minutes": round(eta, 3)},
                            {"interval_68pct_min": round(band, 2) if band else None}, (time.perf_counter() - t0) * 1000)
    return EtaResponse(eta_minutes=eta, model_version=config.ETA_MODEL_VERSION)


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel(order: OrderRequest) -> CancelRiskResponse:
    t0 = time.perf_counter()
    prob = float(STATE["cancel"].predict_proba(_frame(order))[0, 1])
    flag = int(prob >= STATE["threshold"])
    STATE["monitor"].record("/predict/cancel-risk", config.CANCEL_MODEL_VERSION,
                            {"cancel_probability": round(prob, 5), "flag": flag}, round(max(prob, 1 - prob), 4),
                            (time.perf_counter() - t0) * 1000)
    return CancelRiskResponse(cancel_probability=prob, flag=flag, threshold=STATE["threshold"],
                              model_version=config.CANCEL_MODEL_VERSION)


@app.post("/support/ask", response_model=AskResponse)
def support_ask(body: AskRequest) -> AskResponse:
    t0 = time.perf_counter()
    try:
        from app.assistant import ask
        result = ask(body.question)
    except Exception as exc:  # noqa: BLE001 - e.g. index or models unavailable inside a container
        LOGGER.warning("assistant unavailable: %s", exc)
        result = {"answer": config.REFUSAL_TEXT, "refused": True, "sources": [],
                  "guardrails": {"error": "assistant components unavailable"}}
    STATE["monitor"].record("/support/ask", config.ASSISTANT_VERSION,
                            {"refused": result["refused"], "sources": result["sources"]},
                            result["guardrails"].get("top_similarity"), (time.perf_counter() - t0) * 1000)
    return AskResponse(**result)
