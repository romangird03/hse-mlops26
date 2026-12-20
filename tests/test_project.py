import pickle
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from app import app
from train import build_pipeline, prepare_data

LISTING = {
    "latitude": 51.51,
    "longitude": -0.13,
    "accommodates": 2,
    "beds": 1.0,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}
@pytest.fixture
def trained():
    features = pd.DataFrame([LISTING, {**LISTING, "beds": None}])
    model = build_pipeline(features, n_estimators=2).fit(features, [120, 150])
    return model, features

def test_prepare_data():
    data = pd.DataFrame({"price": [120, 120, 150]})
    assert prepare_data(data)["price"].tolist() == [120, 150]

def test_pipeline(trained):
    model, features = trained
    preprocessor = model.named_steps["preprocess"]
    assert np.isfinite(preprocessor.transform(features)).all()
    assert len(model.predict(features)) == len(features)

def test_save_and_load(trained, tmp_path):
    model, features = trained
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(model))
    loaded = pickle.loads(path.read_bytes())
    np.testing.assert_allclose(loaded.predict(features), model.predict(features))

def test_predict_api(trained, tmp_path, monkeypatch):
    model, _ = trained
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(model))
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as client:
        response = client.post("/predict", json=LISTING)
    assert response.status_code == 200
    assert isinstance(response.json()["predicted_price"], (int, float))