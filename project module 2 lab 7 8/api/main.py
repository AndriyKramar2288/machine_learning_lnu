"""FastAPI application: HTTP layer only. Run: ``uvicorn api.main:app --reload --port 8000``."""
import logging
from collections import deque
from functools import lru_cache
from typing import Optional

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from . import config
from .model_service import DEFAULT_PARAMS, ModelNotTrainedError, ModelService, resource_usage
from .schemas import (AggregateRequest, BatchPredictRequest, BatchPredictResponse, GenerateRequest, HealthResponse,
                      PredictRequest, PredictResponse, SensitivityRequest, TrainRequest)

_buffer: deque = deque(maxlen=500)


class _BufferHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        _buffer.append(self.format(record))


logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
_h = _BufferHandler(level=logging.INFO)
_h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
logging.getLogger().addHandler(_h)
log = logging.getLogger("book_api")

app = FastAPI(title="Book Price ML API", version="1.0.0",
              description="Price forecasting for second-hand / antiquarian books.")


@lru_cache
def get_service() -> ModelService:
    return ModelService()


@app.on_event("startup")
def _startup() -> None:
    log.info("API started. data=%s models=%s", config.DATA_DIR, config.MODEL_DIR)


@app.exception_handler(ModelNotTrainedError)
async def _not_trained(_: Request, exc: ModelNotTrainedError):
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def _bad_value(_: Request, exc: ValueError):
    log.warning("Validation error: %s", exc)
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/health", response_model=HealthResponse)
def health(svc: ModelService = Depends(get_service)):
    return svc.health()


@app.get("/system/resources")
def resources():
    return resource_usage()


@app.get("/logs")
def logs(limit: int = 100):
    return {"lines": list(_buffer)[-limit:]}


@app.get("/models")
def models(svc: ModelService = Depends(get_service)):
    return {"algorithms": DEFAULT_PARAMS, "trained": svc.available_models(), "active": svc.active_model()}


@app.get("/data/schema")
def data_schema(svc: ModelService = Depends(get_service)):
    return svc.schema()


@app.get("/data/sample")
def data_sample(n: int = 200, svc: ModelService = Depends(get_service)):
    return svc.sample(n)


@app.post("/data/generate")
def data_generate(req: GenerateRequest, svc: ModelService = Depends(get_service)):
    return svc.generate_data(req.rows, req.seed)


@app.post("/train")
def train(req: TrainRequest, svc: ModelService = Depends(get_service)):
    log.info("Training request: %s", req.model_dump(exclude={"features"}))
    return svc.train(req.model_name, req.features, req.test_size, req.random_state, req.params)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, svc: ModelService = Depends(get_service)):
    price = svc.predict([req.book.model_dump()], req.model_name)[0]
    log.info("Prediction: %.2f", price)
    return PredictResponse(predicted_price=price, model_name=req.model_name or svc.active_model())


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, svc: ModelService = Depends(get_service)):
    preds = svc.predict([b.model_dump() for b in req.books], req.model_name)
    log.info("Batch prediction: %d items", len(preds))
    return BatchPredictResponse(predictions=preds, count=len(preds))


@app.get("/model/info")
def model_info(model_name: Optional[str] = None, svc: ModelService = Depends(get_service)):
    return svc.info(model_name)


@app.get("/model/importance")
def model_importance(model_name: Optional[str] = None, svc: ModelService = Depends(get_service)):
    return {"feature_importance": svc.info(model_name)["feature_importance"]}


@app.post("/analytics/aggregate")
def analytics_aggregate(req: AggregateRequest, svc: ModelService = Depends(get_service)):
    return {"group_by": req.group_by, "rows": svc.aggregate(req.group_by, req.model_name)}


@app.post("/analytics/sensitivity")
def analytics_sensitivity(req: SensitivityRequest, svc: ModelService = Depends(get_service)):
    pts = svc.sensitivity(req.book.model_dump(), req.feature, req.values, req.steps, req.model_name)
    return {"feature": req.feature, "points": pts}
