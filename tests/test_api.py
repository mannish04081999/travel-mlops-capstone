"""
Tests for the Flask API. Run with:  pytest -v
Jenkins runs these tests before building the Docker image.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api.app import app  # noqa: E402

client = app.test_client()
GOOD_FLIGHT = {"from": "Recife (PE)", "to": "Florianopolis (SC)",
               "flightType": "firstClass", "agency": "FlyingDrops"}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["price_model_loaded"] is True


def test_predict_single_flight():
    response = client.post("/predict", json=GOOD_FLIGHT)
    assert response.status_code == 200
    price = response.get_json()["predicted_price"]
    assert 300 < price < 1800          # inside the range seen in the data


def test_predict_many_flights():
    economic = dict(GOOD_FLIGHT, flightType="economic", agency="Rainbow")
    response = client.post("/predict", json=[GOOD_FLIGHT, economic])
    prices = response.get_json()["predicted_price"]
    assert len(prices) == 2
    assert prices[0] > prices[1]       # first class costs more than economic


def test_missing_field_returns_400():
    response = client.post("/predict", json={"from": "Recife (PE)"})
    assert response.status_code == 400


def test_invalid_city_returns_400():
    response = client.post("/predict", json=dict(GOOD_FLIGHT, to="Mumbai"))
    assert response.status_code == 400


def test_predict_gender():
    response = client.post("/predict_gender", json={"name": "Maria Silva"})
    assert response.status_code == 200
    assert response.get_json()["predicted_gender"] in ["male", "female"]
