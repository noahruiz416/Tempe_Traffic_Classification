"""Crash reports from the City of Tempe's live feature service."""
import httpx
import pandas as pd

# Layer 5 is named CrashDataReport_2026 but repeats every row of layer 0.
URL = ("https://services.arcgis.com/lQySeXwbBg53XWDi/arcgis/rest/services/"
       "CrashDataReportforGISstory/FeatureServer/0/query")
PAGE = 2000


def _query(**params):
    response = httpx.get(URL, params={
        "where": "1=1", "outFields": "*", "returnGeometry": "false", "f": "json", **params,
    }, timeout=90)
    response.raise_for_status()
    body = response.json()
    # ArcGIS reports errors in the body with a 200 status.
    if "features" not in body:
        raise ValueError(f"Tempe crash service error: {body.get('error')}")
    return body


def _frame(features):
    crashes = pd.DataFrame([f["attributes"] for f in features])
    crashes["DateTime"] = pd.to_datetime(crashes["DateTime"], unit="ms")
    return crashes


def all_crashes():
    features = []
    while True:
        body = _query(orderByFields="OBJECTID", resultOffset=len(features), resultRecordCount=PAGE)
        features += body["features"]
        if not body.get("exceededTransferLimit"):
            return _frame(features)


def recent_crashes(limit):
    return _frame(_query(orderByFields="DateTime DESC", resultRecordCount=limit)["features"])


def utc_years(crashes):
    """Years whose timestamps are in UTC instead of Arizona time.

    The city stored UTC through 2024 and Arizona time from 2025. The feed does not
    say which, but daylight crashes do: hours 3 to 11 are night in Tempe when read
    as UTC, and include the morning when read as local time.
    """
    daylight = crashes[crashes["Lightcondition"] == "Daylight"]
    morning = daylight["DateTime"].dt.hour.between(3, 11)
    share = morning.groupby(daylight["DateTime"].dt.year).mean()
    return [int(year) for year in share.index[share < 0.1]]


def to_local_time(crashes, years):
    """Arizona keeps UTC-7 all year."""
    is_utc = crashes["DateTime"].dt.year.isin(years)
    local = crashes["DateTime"].where(~is_utc, crashes["DateTime"] - pd.Timedelta(hours=7))
    return crashes.assign(DateTime=local)
