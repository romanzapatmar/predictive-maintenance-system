from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .service import MIN_PREDICT_READINGS, MaintenanceService

service = MaintenanceService()
STATIC = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()  # trains both models (a few seconds)
    yield


app = FastAPI(title="Predictive Maintenance System", version="1.0.0", lifespan=lifespan)


class Reading(BaseModel):
    temperature: float
    vibration: float
    pressure: float
    rpm: float
    current: float
    load: float


class PredictRequest(BaseModel):
    readings: list[Reading] = Field(
        min_length=MIN_PREDICT_READINGS,
        description="Machine's sensor history from its first cycle, oldest first",
    )


def _check(machine_id: str):
    if machine_id not in service.live:
        raise HTTPException(404, f"Unknown machine {machine_id}")


@app.get("/api/health")
def health():
    return {"status": "ok", "machines": len(service.live)}


@app.get("/api/model/metrics")
def metrics():
    return service.metrics


@app.get("/api/fleet")
def fleet():
    return service.fleet()


@app.get("/api/machines/{machine_id}")
def machine(machine_id: str, points: int = Query(150, ge=30, le=400)):
    _check(machine_id)
    return service.machine(machine_id, points)


@app.post("/api/machines/{machine_id}/maintenance")
def maintenance(machine_id: str):
    _check(machine_id)
    return service.maintain(machine_id)


@app.post("/api/simulate/tick")
def tick(steps: int = Query(10, ge=1, le=100)):
    return service.tick(steps)


@app.post("/api/simulate/reset")
def reset():
    return service.reset()


@app.post("/api/predict")
def predict(req: PredictRequest):
    return service.predict([r.model_dump() for r in req.readings])


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
