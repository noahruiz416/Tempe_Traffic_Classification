"""Crash reports from the City of Tempe's live feature service."""
import time

import httpx
import pandas as pd

from .features import RAW

# Layer 5 is named CrashDataReport_2026 but repeats every row of layer 0.
URL = ("https://services.arcgis.com/lQySeXwbBg53XWDi/arcgis/rest/services/"
       "CrashDataReportforGISstory/FeatureServer/0/query")
PAGE = 2000
ATTEMPTS = 3
RETRY_SECONDS = 60
# With fewer daylight crashes than this, a year cannot show whether its times are UTC.
MIN_DAYLIGHT = 100
COLUMNS = {*RAW, "Incidentid", "Injuryseverity", "Totalfatalities"}


def _query(timeout, expect="features", **params):
    response = httpx.get(URL, params={
        "where": "1=1", "outFields": "*", "returnGeometry": "false", "f": "json", **params,
    }, timeout=timeout)
    response.raise_for_status()
    body = response.json()
    # ArcGIS reports errors in the body with a 200 status.
    if not isinstance(body, dict) or not body.get(expect):
        raise ValueError(f"Tempe crash service returned no {expect}: {str(body)[:200]}")
    return body


def _frame(features):
    crashes = pd.DataFrame([f["attributes"] for f in features])
    if missing := COLUMNS - set(crashes.columns):
        raise ValueError(f"Tempe crash service no longer sends {sorted(missing)}")
    crashes["DateTime"] = pd.to_datetime(crashes["DateTime"], unit="ms")
    return crashes


def all_crashes():
    """Every crash. Tries again after a failure, since the city may be updating its data."""
    for _ in range(ATTEMPTS - 1):
        try:
            return _download()
        except (httpx.HTTPError, ValueError) as error:
            print(f"Trying again in {RETRY_SECONDS} seconds: {error!r}")
            time.sleep(RETRY_SECONDS)
    return _download()


def _download():
    """Raises ValueError if the rows do not match the city's own count."""
    expected = _query(90, "count", returnCountOnly="true")["count"]
    features = []
    while True:
        body = _query(90, orderByFields="OBJECTID", resultOffset=len(features),
                      resultRecordCount=PAGE)
        features += body["features"]
        if not body.get("exceededTransferLimit"):
            break
    unique = len({f["attributes"]["OBJECTID"] for f in features})
    if not len(features) == unique == expected:
        raise ValueError(f"Partial download: {len(features)} rows, {unique} of them distinct, "
                         f"but the city counts {expected}")
    return _frame(features)


def recent_crashes(limit):
    body = _query(10, orderByFields="DateTime DESC", resultRecordCount=limit)
    return _frame(body["features"])


def utc_years(crashes):
    """Years whose timestamps are in UTC instead of Arizona time.

    The city stored UTC through 2024 and Arizona time from 2025. The feed does not
    say which, but daylight crashes do: hours 3 to 11 are night in Tempe when read
    as UTC, and include the morning when read as local time. A year with too few of
    them, such as one that has just begun, counts as the year before it.
    """
    daylight = crashes[crashes["Lightcondition"] == "Daylight"]
    morning = daylight["DateTime"].dt.hour.between(3, 11)
    years, is_utc = [], False
    for year, hours in morning.groupby(daylight["DateTime"].dt.year):
        if len(hours) >= MIN_DAYLIGHT:
            is_utc = hours.mean() < 0.1
        if is_utc:
            years.append(int(year))
    return years


def to_local_time(crashes, years):
    """Arizona keeps UTC-7 all year."""
    is_utc = crashes["DateTime"].dt.year.isin(years)
    local = crashes["DateTime"].where(~is_utc, crashes["DateTime"] - pd.Timedelta(hours=7))
    return crashes.assign(DateTime=local)
