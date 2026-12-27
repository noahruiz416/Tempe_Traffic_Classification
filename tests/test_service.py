import logging
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from service import app as app_module
from service import data
from service.features import FEATURES, RAW, build, eligible
from service.model import undo_undersampling
from service.train import check_auc

client = TestClient(app_module.app)
DATA = Path(__file__).parents[1] / "Data"
CRASH = {
    "DateTime": "2026-04-01T22:30:00", "StreetName": "Rural Rd", "CrossStreet": "University Dr",
    "JunctionRelation": "Not Junction Related", "Collisionmanner": "Rear End",
    "Lightcondition": "Dark Lighted", "Weather": "Clear", "SurfaceCondition": "Dry",
    "Unittype_One": "Driver", "Age_Drv1": 30, "Traveldirection_One": "South",
    "Unitaction_One": "Going Straight Ahead", "Violation1_Drv1": "Speed To Fast For Conditions",
    "Unittype_Two": "Driver", "Age_Drv2": 40, "Traveldirection_Two": "South",
    "Unitaction_Two": "Stopped In Trafficway", "Violation1_Drv2": "No Improper Action",
}


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)


@pytest.fixture(scope="module")
def original_crashes():
    raw = pd.read_csv(DATA / "traffic_data.2.csv", encoding="utf-8-sig").dropna()
    raw["DateTime"] = pd.to_datetime(raw["DateTime"].str[:19])
    return raw


def test_features_match_the_original_pipeline(original_crashes):
    crashes = eligible(original_crashes)
    # The original pipeline lost crashes at exactly midnight, and used UTC as is.
    crashes = crashes[crashes["DateTime"].dt.time.astype(str) != "00:00:00"]
    expected = pd.read_csv(next(DATA.glob("Aggregate*")) / "X_input_data.csv")
    pd.testing.assert_frame_equal(
        build(crashes).reset_index(drop=True), expected[FEATURES], check_dtype=False)


def test_utc_years_are_detected_and_shifted(original_crashes):
    local = original_crashes[original_crashes["DateTime"].dt.year == 2019].copy()
    local["DateTime"] = local["DateTime"] - pd.Timedelta(hours=7) + pd.Timedelta(days=365 * 6)
    mixed = pd.concat([original_crashes, local[local["DateTime"].dt.year == 2025]])
    years = data.utc_years(mixed)
    assert years == list(range(2012, 2021))
    shifted = data.to_local_time(
        pd.DataFrame({"DateTime": pd.to_datetime(["2020-06-01 02:00", "2025-06-01 02:00"])}), years)
    assert shifted["DateTime"].dt.hour.tolist() == [19, 2]


def test_undersampling_correction():
    assert undo_undersampling(0.5, 0.01) == pytest.approx(0.01 / 1.01)
    assert undo_undersampling(1.0, 0.01) == pytest.approx(1)


def test_predict():
    body = client.post("/predict", json=CRASH).json()
    assert 0 <= body["estimated_fatal_probability"] <= body["risk_score"] <= 1
    assert body["flagged_high_risk"] == (body["risk_score"] >= 0.5)


def test_predict_converts_offsets_to_arizona_time():
    in_utc = CRASH | {"DateTime": "2026-04-02T05:30:00Z"}
    assert client.post("/predict", json=in_utc).json() == client.post("/predict", json=CRASH).json()


@pytest.mark.parametrize("change", [{"Age_Drv1": 255}, {"Weather": None}, {"typo": 1}])
def test_predict_rejects_bad_input(change):
    assert client.post("/predict", json=CRASH | change).status_code == 422


def test_recent_scores_covered_crashes_only(monkeypatch):
    row = CRASH | {"Incidentid": 1, "Injuryseverity": "No Injury", "AlcoholUse_Drv1": "Alcohol",
                   "AlcoholUse_Drv2": "No Apparent Influence", "DrugUse_Drv1": "No Apparent Influence",
                   "DrugUse_Drv2": "No Apparent Influence"}
    frame = pd.DataFrame([row, row | {"Incidentid": 2, "Unittype_Two": None}])
    frame["DateTime"] = pd.to_datetime(frame["DateTime"])
    assert set(RAW) <= set(frame.columns)
    monkeypatch.setattr(app_module, "recent_crashes", lambda limit: frame)
    body = client.get("/live/recent").json()
    assert (body["fetched"], body["not_covered"]) == (2, 1)
    assert body["crashes"][0]["Incidentid"] == 1


def test_recent_reports_an_outage(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(
        200, json={"error": {"code": 400}}, request=httpx.Request("GET", url)))
    assert client.get("/live/recent").status_code == 502


def test_a_much_worse_model_is_not_saved():
    def info(auc):
        return {"metrics": {"roc_auc": auc}}
    check_auc(info(0.89), info(0.86))
    with pytest.raises(SystemExit, match="Not saved"):
        check_auc(info(0.89), info(0.7))


def test_key_protects_everything_but_health_and_docs(monkeypatch):
    monkeypatch.setenv("API_KEY", "right")
    open_paths = {"/health", "/docs", "/redoc", "/openapi.json"}
    assert {client.get(path).status_code for path in open_paths} == {200}
    paths = app_module.app.openapi()["paths"]
    assert {"/predict", "/model", "/live/recent"} <= set(paths)
    for path in set(paths) - open_paths:
        method = next(iter(paths[path]))
        for headers in ({}, {"X-API-Key": "wrong"}, {"X-API-Key": "\u00e9".encode("latin-1")}):
            # Malformed JSON: the key is checked before the body is read.
            response = client.request(method, path, headers=headers, content="{")
            assert response.status_code == 401
            assert "X-API-Key" in response.json()["detail"]
    assert client.get("/model", headers={"X-API-Key": "right"}).status_code == 200


def test_startup_warns_only_without_a_key(monkeypatch, caplog):
    def warnings():
        caplog.clear()
        with caplog.at_level(logging.WARNING, "service.app"), TestClient(app_module.app):
            return [record for record in caplog.records if record.name == "service.app"]
    assert len(warnings()) == 1
    monkeypatch.setenv("API_KEY", "right")
    assert not warnings()
