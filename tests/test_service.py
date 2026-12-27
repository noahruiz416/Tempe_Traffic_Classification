import asyncio
import json
import logging
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from service import app as app_module
from service import data, train
from service.features import CODED, FEATURES, build, code_list, eligible, known_codes
from service.model import undo_undersampling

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


def test_a_year_that_has_just_begun_counts_as_the_year_before(original_crashes):
    # Five daylight afternoon crashes say nothing about the time zone.
    daylight = original_crashes[original_crashes["Lightcondition"] == "Daylight"]
    early = daylight[daylight["DateTime"].dt.year == 2019].head(5).copy()
    early["DateTime"] = pd.Timestamp("2026-01-02 14:00")
    local = original_crashes.assign(
        DateTime=original_crashes["DateTime"] - pd.Timedelta(hours=7) + pd.Timedelta(days=365 * 9))
    assert data.utc_years(pd.concat([local[local["DateTime"].dt.year == 2025], early])) == []
    early["DateTime"] = pd.Timestamp("2021-01-02 14:00")
    assert data.utc_years(pd.concat([original_crashes, early]))[-1] == 2021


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


@pytest.mark.parametrize("change", [{"Age_Drv1": 255}, {"Weather": None}, {"typo": 1},
                                    {"Weather": "clear"}, {"DrugUse_Drv1": "Yes"}, {"StreetName": ""},
                                    {"Collisionmanner": "Single Vehicle"}])
def test_predict_rejects_bad_input(change):
    assert client.post("/predict", json=CRASH | change).status_code == 422


LIVE = CRASH | {"Incidentid": 1, "Injuryseverity": "No Injury", "Totalfatalities": 0,
                "AlcoholUse_Drv1": "Alcohol", "AlcoholUse_Drv2": "No Apparent Influence",
                "DrugUse_Drv1": "No Apparent Influence", "DrugUse_Drv2": "No Apparent Influence",
                "DateTime": 1775082600000}


def city_replies(monkeypatch, reply):
    """Replace the city's service with reply(params), which returns a JSON body. Returns the calls."""
    calls = []

    def get(url, params, timeout):
        calls.append(params)
        return httpx.Response(200, json=reply(params), request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setitem(app_module._live, "expires", 0.0)
    return calls


def features(rows):
    return {"features": [{"attributes": row} for row in rows]}


def test_recent_scores_covered_crashes_only_and_caches_them(monkeypatch):
    calls = city_replies(monkeypatch, lambda params: features(
        [LIVE, LIVE | {"Incidentid": 2, "Unittype_Two": None}, LIVE | {"Incidentid": 3}]))
    body = client.get("/live/recent?limit=2").json()
    assert (body["fetched"], body["not_covered"]) == (2, 1)
    assert [crash["Incidentid"] for crash in body["crashes"]] == [1]
    assert client.get("/live/recent").json()["fetched"] == 3
    assert len(calls) == 1


def test_recent_scores_and_marks_a_code_that_the_city_added(monkeypatch):
    city_replies(monkeypatch, lambda params: features([LIVE, LIVE | {"Weather": "Haboob"}]))
    known, new = client.get("/live/recent").json()["crashes"]
    assert (known["unknown_codes"], new["unknown_codes"]) == ([], ["Weather"])
    assert 0 <= new["risk_score"] <= 1


@pytest.mark.parametrize("body", [
    {"error": {"code": 400}}, {"features": None}, {"features": []}, [], {"features": [{}]},
    features([{name: value for name, value in LIVE.items() if name != "Weather"}])])
def test_recent_reports_an_outage_and_retries_after_a_minute(monkeypatch, body):
    calls = city_replies(monkeypatch, lambda params: body)
    assert client.get("/live/recent").status_code == 502
    assert client.get("/live/recent").status_code == 502
    assert len(calls) == 1
    monkeypatch.setattr(app_module.time, "monotonic", lambda: app_module._live["expires"])
    city_replies(monkeypatch, lambda params: features([LIVE]))
    assert client.get("/live/recent").status_code == 200


def test_recent_answers_when_the_city_left_the_severity_empty(monkeypatch):
    city_replies(monkeypatch, lambda params: features([LIVE, LIVE | {"Injuryseverity": None}]))
    crashes = client.get("/live/recent").json()["crashes"]
    assert [crash["Injuryseverity"] for crash in crashes] == ["No Injury", None]


def test_a_slow_city_service_does_not_block_the_other_routes(monkeypatch):
    calls = []

    def slow(limit):
        calls.append(limit)
        time.sleep(1)
        raise httpx.ReadTimeout("slow")
    monkeypatch.setattr(app_module, "recent_crashes", slow)
    monkeypatch.setitem(app_module._live, "expires", 0.0)
    # Locks belong to the event loop that first waits for them.
    monkeypatch.setattr(app_module, "_asking", asyncio.Lock())

    async def ask():
        transport = httpx.ASGITransport(app=app_module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as api:
            # More than the 40 worker threads.
            live = [asyncio.create_task(api.get("/live/recent")) for _ in range(60)]
            await asyncio.sleep(0.1)
            assert (await api.get("/health")).status_code == 200
            assert not any(task.done() for task in live)
            return [response.status_code for response in await asyncio.gather(*live)]
    assert asyncio.run(ask()) == [502] * 60
    assert len(calls) == 1


def test_recent_reports_a_timeout(monkeypatch):
    def reply(params):
        raise httpx.ReadTimeout("slow")
    city_replies(monkeypatch, reply)
    assert client.get("/live/recent").status_code == 502


def test_download_must_match_the_citys_count(monkeypatch):
    monkeypatch.setattr(data, "PAGE", 2)
    monkeypatch.setattr(data, "RETRY_SECONDS", 0)
    rows = [LIVE | {"OBJECTID": number} for number in range(3)]

    def city(rows, count):
        def reply(params):
            if params.get("returnCountOnly"):
                return {"count": count}
            start = params["resultOffset"]
            page = rows[start:start + params["resultRecordCount"]]
            return features(page) | {"exceededTransferLimit": start + len(page) < len(rows)}
        return reply
    city_replies(monkeypatch, city(rows, 3))
    assert len(data.all_crashes()) == 3
    for broken in (rows[:2], rows[:2] + rows[:1]):
        city_replies(monkeypatch, city(broken, 3))
        with pytest.raises(ValueError, match="Partial download"):
            data.all_crashes()
    # An empty page that claims there is more used to loop forever.
    city_replies(monkeypatch, lambda params: {"count": 3, "features": [], "exceededTransferLimit": True})
    with pytest.raises(ValueError, match="no features"):
        data.all_crashes()


def test_download_is_tried_again_while_the_city_updates_its_data(monkeypatch):
    waits, counts = [], [2, 1]
    monkeypatch.setattr(data.time, "sleep", waits.append)
    city_replies(monkeypatch, lambda params: {"count": counts.pop(0)}
                 if params.get("returnCountOnly") else features([LIVE | {"OBJECTID": 1}]))
    assert len(data.all_crashes()) == 1
    assert waits == [data.RETRY_SECONDS]


def test_predict_lists_the_known_codes():
    # Drugs were never recorded for the second driver, but both units share one list.
    assert client.post("/predict", json=CRASH | {"DrugUse_Drv2": "Drugs"}).status_code == 200
    error = client.post("/predict", json=CRASH | {"Weather": "clear"}).json()["detail"][0]
    assert error["loc"] == ["body", "Weather"]
    assert "Clear, Cloudy" in error["msg"]


def test_known_codes_cover_both_units():
    codes = known_codes(pd.DataFrame([CRASH | {
        "AlcoholUse_Drv1": "Alcohol", "AlcoholUse_Drv2": "No Apparent Influence",
        "DrugUse_Drv1": "Drugs", "DrugUse_Drv2": "Drugs"}]))
    assert codes["AlcoholUse"] == ["Alcohol", "No Apparent Influence"]
    assert set(codes) == {code_list(name) for name in CODED} == set(app_module.MODEL.info["codes"])


def test_the_artifacts_come_from_one_training_run():
    info = app_module.MODEL.info
    classifier = app_module.MODEL._classifier
    assert info["feature_importance"] == {
        name: pytest.approx(value, abs=0.01) for name, value in
        zip(classifier.feature_names_, classifier.get_feature_importance())}


def test_a_much_worse_model_is_not_saved():
    def info(auc):
        return {"metrics": {"roc_auc": auc}}
    train.check_auc(info(0.89), info(0.86))
    with pytest.raises(SystemExit, match="Not saved"):
        train.check_auc(info(0.89), info(0.7))
    with pytest.raises(SystemExit, match="Not saved"):
        train.check_auc(info(0.82), info(0.79))


def test_doubtful_data_is_not_trained_on():
    old = {"crashes": 100, "fatal_crashes": 10}
    crashes = pd.DataFrame({"Totalfatalities": [1] * 10 + [0] * 90, "Incidentid": range(100)})
    fatal = crashes["Totalfatalities"] > 0
    train.check_data(old, crashes, fatal)
    with pytest.raises(SystemExit, match="crashes fell"):
        train.check_data(old, crashes.head(90), fatal.head(90))
    with pytest.raises(SystemExit, match="fatal_crashes fell"):
        train.check_data(old, crashes, fatal & (crashes.index > 5))
    # The city renames the code for new fatal crashes.
    with pytest.raises(SystemExit, match=r"2 crashes were fatal, such as Incidentid \[10, 11\]"):
        train.check_data(old, crashes.assign(Totalfatalities=[1] * 12 + [0] * 88), fatal)


def test_measure():
    y = pd.Series([1] * 20 + [0] * 980)
    scores = np.r_[np.linspace(0.3, 0.9, 20), np.linspace(0, 0.6, 980)]
    metrics = train.measure(y, scores, scores / 10)
    for name, (low, high) in metrics["interval_95"].items():
        assert low < metrics[name] < high
    assert metrics["fatal_crashes"] == 20
    assert metrics["estimated_fatal_crashes"] == pytest.approx(scores.sum() / 10, abs=0.1)


def test_later_crashes_are_never_trained_on(monkeypatch):
    when = pd.Series(pd.to_datetime(["2023", "2020", "2021", "2022", "2019"] * 2, format="%Y"))
    x, y = pd.DataFrame({"row": range(10)}), pd.Series([1, 1, 0, 0, 0, 0, 0, 1, 1, 0])
    seen = {}

    def held_out(x, y, train_rows, test_rows):
        seen.update(train=when.iloc[train_rows].max(), test=when.iloc[test_rows].min())
        return np.linspace(0, 1, len(test_rows)), np.zeros(len(test_rows))
    monkeypatch.setattr(train, "held_out", held_out)
    monkeypatch.setattr(train, "measure", lambda y, scores, probabilities: {})
    assert train.measure_later(x, y, when) == {"from": "2022-01-01", "crashes": 3}
    assert seen["train"] <= seen["test"]


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e400", '"\\ud800"'])
@pytest.mark.parametrize("field", ["Age_Drv1", "DateTime", "Weather", "typo"])
def test_predict_rejects_values_that_json_cannot_return(field, value):
    body = json.dumps(CRASH | {field: "@"}).replace('"@"', value)
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


@pytest.mark.parametrize("content", [rb'{"\ud800": 1}', rb'"\ud800"', b"\xff\xfe"])
def test_predict_rejects_a_body_that_an_answer_cannot_repeat(content):
    response = client.post("/predict", content=content, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_key_protects_everything_but_health_and_docs(monkeypatch):
    monkeypatch.setenv("API_KEY", "right")
    open_paths = {"/health", "/docs", "/redoc", "/openapi.json"}
    assert {client.get(path).status_code for path in open_paths} == {200}
    paths = app_module.app.openapi()["paths"]
    assert {"/predict", "/model", "/live/recent"} <= set(paths)
    for path in set(paths) - open_paths | {"/unknown"}:
        method = next(iter(paths.get(path, ["get"])))
        for headers in ({}, {"X-API-Key": "wrong"}, {"X-API-Key": "\u00e9".encode("latin-1")},
                        # Older Starlette versions read the path of this as /health.
                        {"Host": "testserver/health?"}):
            # Malformed JSON: the key is checked before the body is read.
            response = client.request(method, path, headers=headers, content="{")
            assert response.status_code == 401
            assert "X-API-Key" in response.json()["detail"]
    assert client.get("/model", headers={"X-API-Key": "right"}).status_code == 200


def test_open_paths_stay_open_behind_a_path_prefix(monkeypatch):
    monkeypatch.setenv("API_KEY", "right")
    prefixed = TestClient(app_module.app, root_path="/api")
    assert prefixed.get("/api/health").status_code == 200
    assert prefixed.get("/api/docs").status_code == 200
    for path in ("/api/model", "/model", "/api/health/model", "/apihealth", "/api/api/health"):
        assert prefixed.get(path).status_code == 401


def test_key_can_have_accents(monkeypatch):
    monkeypatch.setenv("API_KEY", "cl\u00e9")
    assert client.get("/model", headers={"X-API-Key": "cl\u00e9".encode()}).status_code == 200
    assert client.get("/model", headers={"X-API-Key": "cle"}).status_code == 401


def test_startup_warns_only_without_a_key(monkeypatch, caplog):
    def warnings():
        caplog.clear()
        with caplog.at_level(logging.WARNING, "service.app"), TestClient(app_module.app):
            return [record for record in caplog.records if record.name == "service.app"]
    assert len(warnings()) == 1
    monkeypatch.setenv("API_KEY", "right")
    assert not warnings()
