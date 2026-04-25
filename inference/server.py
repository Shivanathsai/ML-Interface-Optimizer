"""
server.py — FastAPI Async Inference Server

Endpoints:
  POST /predict       — Single or batch inference
  GET  /metrics       — Engine performance metrics
  GET  /health        — Health check

Usage:
  uvicorn inference.server:app --host 0.0.0.0 --port 8000 --workers 1
"""

import uuid
import asyncio
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional
import sys
sys.path.insert(0, ".")

from inference.engine import InferenceEngine, InferenceRequest
from training.model import TransformerClassifier

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ML Inference Optimizer",
    description="High-throughput Transformer inference with dynamic batching",
    version="0.1.0",
)

# Engine initialized at startup
engine: Optional[InferenceEngine] = None


@app.on_event("startup")
async def startup():
    global engine

    # Load quantized model if available, else FP32
    try:
        ckpt = torch.load("checkpoints/model_quantized.pt", map_location="cpu")
        model = ckpt["model"]
        print("Loaded INT8 quantized model")
    except FileNotFoundError:
        model = TransformerClassifier()
        print("No checkpoint found — using untrained FP32 model (demo mode)")

    engine = InferenceEngine(
        model=model,
        max_batch_size=32,
        max_wait_ms=10.0,
        use_fused_ops=True,
    )
    print("Inference engine started")


@app.on_event("shutdown")
async def shutdown():
    if engine:
        engine.shutdown()


# ── Request/Response schemas ──────────────────────────────────────────────────

class PredictRequest(BaseModel):
    input_ids: List[int] = Field(..., min_items=1, max_items=128,
                                  description="Tokenized input sequence (max 128 tokens)")
    top_k: int = Field(default=1, ge=1, le=10, description="Return top-k class probabilities")


class PredictResponse(BaseModel):
    request_id: str
    predictions: List[dict]       # [{"class": int, "probability": float}]
    latency_ms: float


class BatchPredictRequest(BaseModel):
    inputs: List[PredictRequest] = Field(..., min_items=1, max_items=64)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Single inference request.
    Internally batched with concurrent requests via dynamic batching engine.
    """
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    # Pad/truncate to 128
    ids = request.input_ids[:128]
    ids += [0] * (128 - len(ids))
    input_ids = torch.tensor(ids, dtype=torch.long)

    req_id = str(uuid.uuid4())
    loop = asyncio.get_event_loop()
    future = loop.create_future()

    inf_request = InferenceRequest(
        request_id=req_id,
        input_ids=input_ids,
        future=future,
    )

    import time
    t0 = time.perf_counter()
    engine.submit(inf_request)

    # Await result (non-blocking — other requests served concurrently)
    try:
        logits = await asyncio.wait_for(future, timeout=5.0)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Inference timeout")

    latency_ms = (time.perf_counter() - t0) * 1000
    probs = torch.softmax(logits, dim=-1)
    top_k_probs, top_k_ids = probs.topk(request.top_k)

    predictions = [
        {"class": int(cls), "probability": round(float(prob), 4)}
        for cls, prob in zip(top_k_ids.tolist(), top_k_probs.tolist())
    ]

    return PredictResponse(
        request_id=req_id,
        predictions=predictions,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/predict/batch")
async def predict_batch(request: BatchPredictRequest):
    """
    Submit multiple requests concurrently — all processed in parallel
    by the dynamic batching engine.
    """
    tasks = [predict(req) for req in request.inputs]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return {"results": results, "count": len(results)}


@app.get("/metrics")
async def get_metrics():
    """Return engine performance metrics."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return engine.get_metrics()


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "engine_running": engine is not None,
        "queue_depth": engine._queue.qsize() if engine else 0,
    }
