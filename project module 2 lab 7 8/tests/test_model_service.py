import pytest

from api import data_gen
from api.model_service import ModelNotTrainedError

FAST = {"n_estimators": 15}


def test_data_shape():
    df = data_gen.generate(300)
    assert df.shape[1] - 1 == len(data_gen.ALL_FEATURES) == 41 and (df.price > 0).all()


def test_predict_before_train(service):
    with pytest.raises(ModelNotTrainedError):
        service.predict([{}])


def test_train_persist_predict(service):
    res = service.train("random_forest", params=FAST)
    assert {"mae", "rmse", "r2", "mape"} <= set(res["metrics"])
    rec = service.schema()["defaults"]
    first = service.predict([rec])
    assert first == service.__class__(service.data_dir, service.model_dir).predict([rec])  # reloaded from disk


def test_validation(service):
    service.train("random_forest", params=FAST)
    rec = service.schema()["defaults"]
    with pytest.raises(ValueError):
        service.predict([{**rec, "genre": "Unknown"}])
    with pytest.raises(ValueError):
        service.predict([{**rec, "pages": -5}])


def test_analytics(service):
    service.train("random_forest", features=["genre", "pages", "condition", "pub_year"], params=FAST)
    rows = service.aggregate("genre")
    assert sum(r["count"] for r in rows) == service.info()["n_test"]
    rec = service.schema()["defaults"]
    assert len(service.sensitivity(rec, "pages", None, 5)) == 5
    with pytest.raises(ValueError):
        service.sensitivity(rec, "views", None, 5)  # not used by the model


def test_unsupported_param(service):
    with pytest.raises(ValueError):
        service.train("random_forest", params={"bogus": 1})
