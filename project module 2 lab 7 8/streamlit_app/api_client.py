"""Thin REST client used by the Streamlit app (no ML imports on purpose)."""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import requests


class ApiError(Exception):
    """User-friendly API failure."""


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 30, train_timeout: float = 900, log: list | None = None):
        self.base_url, self.timeout, self.train_timeout = base_url.rstrip("/"), timeout, train_timeout
        self.log = log if log is not None else []

    def _call(self, method: str, path: str, *, json: Any = None, params: dict | None = None,
              timeout: float | None = None, record: bool = True) -> Any:
        t0, status, err = time.perf_counter(), None, ""
        try:
            r = requests.request(method, self.base_url + path, json=json, params=params, timeout=timeout or self.timeout)
            status = r.status_code
            if not r.ok:
                try:
                    detail = r.json().get("detail", r.text)
                except ValueError:
                    detail = r.text
                if isinstance(detail, list):  # pydantic validation errors
                    detail = "; ".join(f"{'.'.join(map(str, d['loc'][1:]))}: {d['msg']}" for d in detail)
                err = f"{detail}"
                raise ApiError(f"API error {status}: {detail}")
            return r.json()
        except requests.ConnectionError as exc:
            err = "connection refused"
            raise ApiError(f"API is unavailable at {self.base_url}. Is the FastAPI service running?") from exc
        except requests.Timeout as exc:
            err = "timeout"
            raise ApiError("The API request timed out.") from exc
        finally:
            if record:
                self.log.append({"time": datetime.now().strftime("%H:%M:%S"), "method": method, "path": path,
                                 "status": status, "ms": round((time.perf_counter() - t0) * 1000), "error": err})

    def health(self): return self._call("GET", "/health", timeout=3)
    def resources(self): return self._call("GET", "/system/resources", timeout=3, record=False)
    def server_logs(self): return self._call("GET", "/logs")["lines"]
    def models(self): return self._call("GET", "/models")
    def schema(self): return self._call("GET", "/data/schema", timeout=120)
    def sample(self, n=200): return self._call("GET", "/data/sample", params={"n": n})
    def generate_data(self, rows): return self._call("POST", "/data/generate", json={"rows": rows}, timeout=120)
    def train(self, payload): return self._call("POST", "/train", json=payload, timeout=self.train_timeout)
    def info(self, model_name=None): return self._call("GET", "/model/info", params={"model_name": model_name} if model_name else None)
    def predict(self, book, model_name=None): return self._call("POST", "/predict", json={"book": book, "model_name": model_name})
    def predict_batch(self, books, model_name=None): return self._call("POST", "/predict/batch", json={"books": books, "model_name": model_name}, timeout=120)
    def aggregate(self, group_by, model_name=None): return self._call("POST", "/analytics/aggregate", json={"group_by": group_by, "model_name": model_name})["rows"]
    def sensitivity(self, book, feature, model_name=None, steps=15):
        return self._call("POST", "/analytics/sensitivity", json={"book": book, "feature": feature, "steps": steps, "model_name": model_name})["points"]
