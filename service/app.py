"""Fatal crash risk API: uvicorn service.app:app"""
import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NaiveDatetime

from .data import recent_crashes, to_local_time
from .features import eligible
from .model import FatalityModel

MODEL = FatalityModel()
app = FastAPI(title="Tempe fatal crash risk")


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


@app.get("/model")
def model():
    return MODEL.info


@app.post("/predict")
def predict(crash: Crash):
    row = crash.model_dump()
    when = pd.Timestamp(row["DateTime"])
    row["DateTime"] = when.tz_convert("America/Phoenix").tz_localize(None) if when.tz else when
    return MODEL.score(pd.DataFrame([row]))[0]


@app.get("/live/recent")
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
