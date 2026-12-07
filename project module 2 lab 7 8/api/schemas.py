"""Pydantic request / response schemas (Book is built from the shared feature spec)."""
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from .data_gen import BIN, CAT, NUM

_fields: dict[str, Any] = {}
for _c, (_lo, _hi) in NUM.items():
    _fields[_c] = (Optional[float], Field(None, ge=_lo, le=_hi))
for _c in CAT:
    _fields[_c] = (Optional[str], Field(None, description=f"One of {CAT[_c]}"))
for _c in BIN:
    _fields[_c] = (Optional[int], Field(None, ge=0, le=1))

Book = create_model("Book", __config__=ConfigDict(extra="forbid"), **_fields)
ModelName = Literal["random_forest", "xgboost", "lightgbm"]


class TrainRequest(BaseModel):
    model_name: ModelName = "random_forest"
    features: Optional[list[str]] = None
    test_size: float = Field(0.2, gt=0.05, lt=0.5)
    random_state: int = 42
    params: dict[str, Any] = Field(default_factory=dict)


class PredictRequest(BaseModel):
    book: Book  # type: ignore[valid-type]
    model_name: Optional[ModelName] = None


class BatchPredictRequest(BaseModel):
    books: list[Book] = Field(min_length=1, max_length=5000)  # type: ignore[valid-type]
    model_name: Optional[ModelName] = None


class PredictResponse(BaseModel):
    predicted_price: float
    currency: str = "EUR"
    model_name: Optional[str] = None


class BatchPredictResponse(BaseModel):
    predictions: list[float]
    count: int
    currency: str = "EUR"


class GenerateRequest(BaseModel):
    rows: int = Field(20000, ge=500, le=200000)
    seed: int = 42


class AggregateRequest(BaseModel):
    group_by: str
    model_name: Optional[ModelName] = None


class SensitivityRequest(BaseModel):
    book: Book  # type: ignore[valid-type]
    feature: str
    values: Optional[list[Any]] = None
    steps: int = Field(15, ge=3, le=60)
    model_name: Optional[ModelName] = None


class HealthResponse(BaseModel):
    status: str
    model_available: bool
    active_model: Optional[str] = None
    data_available: bool
