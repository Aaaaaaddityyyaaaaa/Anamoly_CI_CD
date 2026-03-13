from pydantic import BaseModel
from fastapi import FastAPI ,HTTPException
import pymongo
import os
import pandas
import numpy as np
from app.model_wrapper import ModelWrapper
from app.config import Settings
from typing import Deque , Dict ,Optional ,List
from prometheus_client import generate_latest , Counter , Histogram ,CONTENT_TYPE_LATEST
from fastapi.responses import Response
from pymongo import MongoClient
import logging ,time
from collections import deque


log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI()

settings = Settings()

model = ModelWrapper(scaler_name=settings.scaler_name , model_dir=settings.model_dir , model_name=settings.model_name , threshhold_name=settings.model_name )

STREAM_BUFFERS: Dict[str, Deque[float]] = {}

class PredictRequest(BaseModel) :
  ts : Optional[float]
  values: List[float]
  window: Optional[int] = None

class PredictPointRequest(BaseModel):
    """Streaming request: a single new value for a given stream."""
    stream_id: str = "default"
    ts: Optional[float] = None
    value: float
    window: Optional[int] = None

PRED_COUNTER = Counter("predictions_total", "Number of predictions", ["label"])



@app.get("/health")
def get_health() :
  return {"health update" : model.isLoaded}

@app.get("/metrics")
def get_metrics():
  metrics = generate_latest()
  return Response(content=metrics , media_type=CONTENT_TYPE_LATEST)

@app.post("/predict")
def predict(req: PredictRequest):
    if not model.is_loaded():
        raise HTTPException(status_code=503, detail="model not loaded; train the model and place in models/")
    import numpy as np
    series = np.array(req.values, dtype=float)
    if series.ndim != 1:
        raise HTTPException(status_code=400, detail="values must be a 1-d list of floats")
    window = int(req.window or model.default_window())
    err, flags, end_idx = model.score_series(series, window=window)
    last_err = float(err[-1]) if len(err)>0 else 0.0
    last_flag = int(flags[-1]) if len(flags)>0 else 0
    label = "anomaly" if last_flag==1 else ("warmup" if len(series) < window else "normal")
    PRED_COUNTER.labels(label=label).inc()
    try:
        client = MongoClient(settings.mongo_uri)
        col = client[settings.mongo_db][settings.mongo_col]
        col.insert_one({
            "ts": float(req.ts) if req.ts is not None else time.time(),
            "kind": "batch",
            "input_len": int(len(series)),
            "window": int(window),
            "last_error": last_err,
            "last_flag": last_flag,
            "label": label,
        })
    except Exception as e:
        log.warning("mongo write failed: %s", e)
    return {"last_error": last_err, "last_flag": last_flag, "label": label}


@app.post("/predict_point")
def predict_point(req: PredictPointRequest):
    """Streaming anomaly scoring.

    - Keeps a ring buffer of the last `window` points per stream_id.
    - Returns label=warmup until enough points have arrived.
    """
    if not model.is_loaded():
        raise HTTPException(status_code=503, detail="model not loaded; train the model and place in models/")

    window = int(req.window or model.default_window())
    buf = STREAM_BUFFERS.get(req.stream_id)
    if buf is None or buf.maxlen != window:
        buf = deque(maxlen=window)
        STREAM_BUFFERS[req.stream_id] = buf

    buf.append(float(req.value))

    if len(buf) < window:
        label = "warmup"
        last_err = 0.0
        last_flag = 0
    else:
        last_err = model.score_window(np.array(list(buf), dtype=float))
        last_flag = int(last_err >= float(model.threshold))
        label = "anomaly" if last_flag == 1 else "normal"

    PRED_COUNTER.labels(label=label).inc()

    try:
        client = MongoClient(settings.mongo_uri)
        col = client[settings.mongo_db][settings.mongo_col]
        col.insert_one({
            "ts": float(req.ts) if req.ts is not None else time.time(),
            "kind": "stream",
            "stream_id": req.stream_id,
            "window": int(window),
            "value": float(req.value),
            "error": float(last_err),
            "flag": int(last_flag),
            "label": label,
        })
    except Exception as e:
        log.warning("mongo write failed: %s", e)

    return {
        "stream_id": req.stream_id,
        "buffer_len": len(buf),
        "window": int(window),
        "error": float(last_err),
        "flag": int(last_flag),
        "label": label,
    }