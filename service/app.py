"""Fatal crash risk API: uvicorn service.app:app"""
import logging
import os
import secrets
from contextlib import asynccontextmanager

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NaiveDatetime

from .data import recent_crashes, to_local_time
from .features import eligible
from .model import FatalityModel

MODEL = FatalityModel()
OPEN_PATHS = {"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
# The middleware checks the key. This only gives /docs its Authorize button.
KEYED = [Security(APIKeyHeader(name="X-API-Key", auto_error=False))]


@asynccontextmanager
async def lifespan(app):
    if not os.environ.get("API_KEY"):
        logging.getLogger(__name__).warning("API_KEY is not set, so anyone can call this API")
    yield


app = FastAPI(title="Tempe fatal crash risk", lifespan=lifespan)


@app.middleware("http")
async def require_key(request, call_next):
    """Middleware, so that a new route is protected unless it is listed in OPEN_PATHS."""
    expected = os.environ.get("API_KEY")
    if expected and request.url.path not in OPEN_PATHS:
        sent = request.headers.get("X-API-Key", "")
        if not secrets.compare_digest(sent.encode(), expected.encode()):
            return JSONResponse({"detail": "Missing or invalid X-API-Key header"}, 401)
    return await call_next(request)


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


@app.get("/live/recent", dependencies=KEYED)
def recent(limit: int = Query(25, ge=1, le=200)):
    """Fetch the city's newest crash reports and score those the model covers."""
    try:
        crashes = recent_crashes(limit)
    except (httpx.HTTPError, KeyError, ValueError) as error:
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
