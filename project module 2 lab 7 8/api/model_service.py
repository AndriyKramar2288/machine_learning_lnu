"""ML logic: data access, training, persistence, inference and analytics (no HTTP here)."""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import config, data_gen
from .data_gen import ALL_FEATURES, BIN, CAT, NUM, TARGET

log = logging.getLogger("book_api.model")

DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "random_forest": {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 2},
    "xgboost": {"n_estimators": 300, "learning_rate": 0.08, "max_depth": 6},
    "lightgbm": {"n_estimators": 300, "learning_rate": 0.08, "num_leaves": 31},
}


class ModelNotTrainedError(RuntimeError):
    """Raised when inference/analytics is requested before any model exists."""


def make_regressor(name: str, params: dict[str, Any], seed: int):
    """Build a regressor from a whitelist of parameters."""
    if name not in DEFAULT_PARAMS:
        raise ValueError(f"Unknown model '{name}'. Available: {list(DEFAULT_PARAMS)}")
    defaults = DEFAULT_PARAMS[name]
    unknown = set(params) - set(defaults)
    if unknown:
        raise ValueError(f"Unsupported parameter(s) for {name}: {sorted(unknown)}")
    p = {**defaults, **params}
    for k, v in p.items():  # JSON numbers arrive as floats
        if isinstance(v, float) and v.is_integer() and not isinstance(defaults[k], float):
            p[k] = int(v)
    if name == "random_forest":
        p["max_depth"] = p["max_depth"] or None  # 0 / None -> unlimited
        return RandomForestRegressor(**p, random_state=seed, n_jobs=-1)
    try:
        if name == "xgboost":
            from xgboost import XGBRegressor
            return XGBRegressor(**p, random_state=seed, n_jobs=-1, tree_method="hist")
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**p, random_state=seed, n_jobs=-1, verbose=-1)
    except ImportError as exc:
        raise ValueError(f"Package for '{name}' is not installed: {exc}") from exc


def build_pipeline(features: list[str], name: str, params: dict[str, Any], seed: int) -> Pipeline:
    """Preprocessing (imputation + one-hot) and a log-target regressor in one Pipeline."""
    cat = [f for f in features if f in CAT]
    num = [f for f in features if f in NUM or f in BIN]
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    model = TransformedTargetRegressor(make_regressor(name, params, seed), func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("prep", prep), ("model", model)])


def to_records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe records (NaN -> null, numpy -> python)."""
    return json.loads(df.to_json(orient="records"))


def resource_usage() -> dict[str, Any]:
    """CPU / RAM and (if available) GPU utilisation of the API host."""
    gpu = None
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2).stdout
            u, mu, mt = [float(x) for x in out.strip().splitlines()[0].split(",")]
            gpu = {"utilization_pct": u, "memory_used_mb": mu, "memory_total_mb": mt}
        except Exception:  # noqa: BLE001
            gpu = None
    vm = psutil.virtual_memory()
    return {"cpu_pct": psutil.cpu_percent(interval=0.2), "ram_pct": vm.percent,
            "ram_used_gb": round(vm.used / 1e9, 2), "gpu": gpu}


class ModelService:
    """Stateless w.r.t. models: every artifact is persisted with joblib in ``model_dir``."""

    def __init__(self, data_dir: Path | None = None, model_dir: Path | None = None) -> None:
        self.data_dir = Path(data_dir or config.DATA_DIR)
        self.model_dir = Path(model_dir or config.MODEL_DIR)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.data_path = self.data_dir / "books.csv"
        self._active_file = self.model_dir / "active.txt"

    # ---------- data ----------
    def generate_data(self, rows: int, seed: int = config.RANDOM_STATE) -> dict[str, Any]:
        df = data_gen.generate(rows, seed)
        df.to_csv(self.data_path, index=False)
        log.info("Dataset generated: %d rows", rows)
        return {"rows": len(df), "columns": df.shape[1], "path": str(self.data_path)}

    def load_data(self) -> pd.DataFrame:
        if not self.data_path.exists():
            self.generate_data(config.DEFAULT_ROWS)
        return pd.read_csv(self.data_path)

    def schema(self) -> dict[str, Any]:
        df = self.load_data()
        numeric = {c: {"min": NUM[c][0], "max": NUM[c][1], "median": float(df[c].median()),
                       "p02": float(df[c].quantile(.02)), "p98": float(df[c].quantile(.98))} for c in NUM}
        defaults = {c: float(df[c].median()) for c in NUM} | {c: str(df[c].mode()[0]) for c in CAT} | {c: int(df[c].mode()[0]) for c in BIN}
        return {"target": TARGET, "numeric": numeric, "categorical": CAT, "binary": BIN,
                "features": ALL_FEATURES, "defaults": defaults, "rows": len(df)}

    def sample(self, n: int) -> dict[str, Any]:
        s = self.load_data().sample(min(n, 5000), random_state=0)
        return {"books": to_records(s[ALL_FEATURES]), "actual_price": s[TARGET].tolist()}

    # ---------- training ----------
    def train(self, model_name: str = "random_forest", features: list[str] | None = None, test_size: float = 0.2,
              random_state: int = config.RANDOM_STATE, params: dict[str, Any] | None = None) -> dict[str, Any]:
        features = features or ALL_FEATURES
        bad = set(features) - set(ALL_FEATURES)
        if bad:
            raise ValueError(f"Unknown features: {sorted(bad)}")
        df = self.load_data()
        train_idx, test_idx = train_test_split(df.index, test_size=test_size, random_state=random_state)
        pipe = build_pipeline(features, model_name, params or {}, random_state)
        t0 = datetime.now()
        pipe.fit(df.loc[train_idx, features], df.loc[train_idx, TARGET])
        seconds = (datetime.now() - t0).total_seconds()
        test = df.loc[test_idx].copy()
        test["predicted"] = pipe.predict(test[features]).round(2)
        y, p = test[TARGET].to_numpy(), test["predicted"].to_numpy()
        metrics = {"mae": float(mean_absolute_error(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p))),
                   "r2": float(r2_score(y, p)), "mape": float(np.mean(np.abs(y - p) / y) * 100)}
        meta = {"model_name": model_name, "features": features, "params": {**DEFAULT_PARAMS[model_name], **(params or {})},
                "test_size": test_size, "random_state": random_state, "n_train": len(train_idx), "n_test": len(test_idx),
                "metrics": metrics, "train_seconds": round(seconds, 2),
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "feature_importance": self._importance(pipe, features)}
        joblib.dump({"pipeline": pipe, "meta": meta, "test_df": test}, self.model_dir / f"{model_name}.joblib")
        self._active_file.write_text(model_name)
        log.info("Trained %s in %.1fs: %s", model_name, seconds, metrics)
        k = min(1500, len(test))
        return {**meta, "actual_vs_predicted": {"actual": y[:k].tolist(), "predicted": p[:k].tolist()}}

    @staticmethod
    def _importance(pipe: Pipeline, features: list[str]) -> list[dict[str, Any]]:
        """Importances of one-hot columns summed back to the original features."""
        names = pipe.named_steps["prep"].get_feature_names_out()
        imp = pipe.named_steps["model"].regressor_.feature_importances_
        out = {f: 0.0 for f in features}
        for n, v in zip(names, imp):
            col = n.split("__", 1)[1]
            owner = next((f for f in features if col == f or (f in CAT and col.startswith(f + "_"))), None)
            if owner:
                out[owner] += float(v)
        return [{"feature": k, "importance": v} for k, v in sorted(out.items(), key=lambda kv: -kv[1])]

    # ---------- artifacts ----------
    def active_model(self) -> str | None:
        return self._active_file.read_text().strip() if self._active_file.exists() else None

    def available_models(self) -> list[str]:
        return sorted(p.stem for p in self.model_dir.glob("*.joblib"))

    def _load(self, name: str | None = None) -> dict[str, Any]:
        name = name or self.active_model()
        path = self.model_dir / f"{name}.joblib"
        if not name or not path.exists():
            raise ModelNotTrainedError("No trained model available. Call POST /train first.")
        return joblib.load(path)

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "model_available": self.active_model() is not None,
                "active_model": self.active_model(), "data_available": self.data_path.exists()}

    def info(self, name: str | None = None) -> dict[str, Any]:
        meta = dict(self._load(name)["meta"])
        return {**meta, "status": "trained", "trained_models": self.available_models(), "active": self.active_model()}

    # ---------- inference ----------
    def predict(self, records: list[dict], name: str | None = None) -> list[float]:
        art = self._load(name)
        df = data_gen.validate_frame(pd.DataFrame(records))
        return np.round(art["pipeline"].predict(df[art["meta"]["features"]]), 2).tolist()

    # ---------- analytics ----------
    def aggregate(self, group_by: str, name: str | None = None) -> list[dict[str, Any]]:
        if group_by not in CAT and group_by not in BIN:
            raise ValueError(f"group_by must be categorical or binary: {list(CAT) + BIN}")
        t = self._load(name)["test_df"].copy()
        t["abs_err"] = (t[TARGET] - t["predicted"]).abs()
        t["ape"] = t["abs_err"] / t[TARGET] * 100
        g = t.groupby(group_by, dropna=False).agg(
            count=(TARGET, "size"), mean_actual=(TARGET, "mean"), median_actual=(TARGET, "median"),
            mean_predicted=("predicted", "mean"), median_predicted=("predicted", "median"),
            mae=("abs_err", "mean"), mape=("ape", "mean")).round(2).reset_index()
        return to_records(g.sort_values("count", ascending=False))

    def sensitivity(self, record: dict, feature: str, values: list | None, steps: int, name: str | None = None) -> list[dict]:
        art = self._load(name)
        if feature not in art["meta"]["features"]:
            raise ValueError(f"The active model was not trained on '{feature}'.")
        if values is None:
            if feature in CAT:
                values = CAT[feature]
            elif feature in BIN:
                values = [0, 1]
            else:
                s = self.load_data()[feature]
                values = np.linspace(s.quantile(.02), s.quantile(.98), steps).round(2).tolist()
        rows = [{**record, feature: v} for v in values]
        return [{"value": v, "predicted_price": p} for v, p in zip(values, self.predict(rows, name))]
