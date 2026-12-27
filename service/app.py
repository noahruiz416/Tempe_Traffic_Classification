"""Fatal crash risk API: uvicorn service.app:app"""
import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NaiveDatetime

from .data import recent_crashes, to_local_time
from .features import eligible
from .model import FatalityModel

logger = logging.getLogger(__name__)
MODEL = FatalityModel()
MAX_LIVE = 200
LIVE_CACHE_SECONDS = 300
OPEN_PATHS = {"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
# The middleware checks the key. This only gives /docs its Authorize button.
KEYED = [Security(APIKeyHeader(name="X-API-Key", auto_error=False))]


@asynccontextmanager
async def lifespan(app):
    if not os.environ.get("API_KEY"):
        logger.warning("API_KEY is not set, so anyone can call this API")
    yield


app = FastAPI(title="Tempe fatal crash risk", lifespan=lifespan)


@app.middleware("http")
async def require_key(request, call_next):
    """Middleware, so that a new route is protected unless it is listed in OPEN_PATHS."""
    expected = os.environ.get("API_KEY")
    # Not request.url.path: older Starlette versions let a forged Host header change it.
    if expected and request.scope["path"] not in OPEN_PATHS:
        # Bytes, because compare_digest refuses text with accents. Headers arrive as Latin-1.
        sent = request.headers.get("X-API-Key", "").encode("latin-1")
        if not secrets.compare_digest(sent, expected.encode()):
            return JSONResponse({"detail": "Missing or invalid X-API-Key header"}, 401)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, error):
    """Leaves out the submitted values. Some, like NaN, cannot be sent back as JSON."""
    detail = [{key: e[key] for key in ("type", "loc", "msg")} for e in error.errors()]
    return Response(json.dumps({"detail": detail}), 422, media_type="application/json")


class Crash(BaseModel):
    """One two-unit crash, with the city's field names and category values."""
    model_config = ConfigDict(extra="forbid")

    DateTime: AwareDatetime | NaiveDatetime = Field(
        description="Arizona time unless it carries an offset")
    StreetName: str
    CrossStreet: str
    JunctionRelation: str
    Collisionmanner: str
    Lightcondition: str
    Weather: str
    SurfaceCondition: str
    Unittype_One: str
    Age_Drv1: int = Field(ge=0, lt=100)
    Traveldirection_One: str
    Unitaction_One: str
    Violation1_Drv1: str
    AlcoholUse_Drv1: str = "No Apparent Influence"
    DrugUse_Drv1: str = "No Apparent Influence"
    Unittype_Two: str
    Age_Drv2: int = Field(ge=0, lt=100)
    Traveldirection_Two: str
    Unitaction_Two: str
    Violation1_Drv2: str
    AlcoholUse_Drv2: str = "No Apparent Influence"
    DrugUse_Drv2: str = "No Apparent Influence"


@app.get("/health")
def health():
    return {"status": "ok", "trained_at": MODEL.info["trained_at"]}


@app.get("/model", dependencies=KEYED)
def model():
    return MODEL.info


@app.post("/predict", dependencies=KEYED)
def predict(crash: Crash):
    row = crash.model_dump()
    when = pd.Timestamp(row["DateTime"])
    row["DateTime"] = when.tz_convert("America/Phoenix").tz_localize(None) if when.tz else when
    return MODEL.score(pd.DataFrame([row]))[0]


_live = {"crashes": None, "expires": 0.0}


def cached_recent_crashes():
    """The newest crashes, fetched from the city at most once every LIVE_CACHE_SECONDS."""
    if time.monotonic() >= _live["expires"]:
        _live["crashes"] = recent_crashes(MAX_LIVE)
        _live["expires"] = time.monotonic() + LIVE_CACHE_SECONDS
    return _live["crashes"]


@app.get("/live/recent", dependencies=KEYED)
def recent(limit: int = Query(25, ge=1, le=MAX_LIVE)):
    """Fetch the city's newest crash reports and score those the model covers."""
    try:
        crashes = cached_recent_crashes().head(limit)
    except (httpx.HTTPError, KeyError, ValueError) as error:
        logger.warning("Live crashes failed: %r", error)
        raise HTTPException(502, "The Tempe crash service is unavailable") from error
    covered = eligible(to_local_time(crashes, MODEL.info["utc_years"]))
    scores = MODEL.score(covered) if len(covered) else []
    return {
        "fetched": len(crashes),
        "not_covered": len(crashes) - len(covered),
        "crashes": [
            {"Incidentid": int(row.Incidentid), "DateTime": row.DateTime.isoformat(),
             "StreetName": row.StreetName, "CrossStreet": row.CrossStreet,
             "Injuryseverity": row.Injuryseverity, **score}
            for row, score in zip(covered.itertuples(), scores)],
    }
