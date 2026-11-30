from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
from chronoroute import _fast_router as fr
from chronoroute.sim.baseline import build_historical_od_table, lookup_travel_min
from chronoroute.sim.dynamic_sim import build_zone_index_and_matrix

PROC_DIR = Path("data/processed")

_ZONES: List[int] = []
_OD_MAP = {}
_FALLBACK = 10.0


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global _ZONES, _OD_MAP, _FALLBACK
    train_path = PROC_DIR / "train_trips.parquet"
    if train_path.exists():
        df = pd.read_parquet(train_path, columns=["PULocationID", "DOLocationID", "duration_min"])
        _ZONES = sorted(set(df["PULocationID"].unique()).union(set(df["DOLocationID"].unique())))
        _OD_MAP, _FALLBACK = build_historical_od_table(df)
    yield


app = FastAPI(title="ChronoRoute Decision API", version="0.1.0", lifespan=lifespan)


class OrderPayload(BaseModel):
    origin_zone: int
    dest_zone: int
    release_min: float = Field(..., ge=0.0)
    deadline_min: float = Field(..., ge=0.0)
    est_transit_min: float = Field(..., gt=0.0)


class VehiclePayload(BaseModel):
    zone_idx: int = Field(..., ge=0)
    available_at_min: float = Field(..., ge=0.0)


class DispatchRequest(BaseModel):
    orders: List[OrderPayload]
    vehicles: List[VehiclePayload]
    late_penalty_per_min: float = 2.0
    stability_penalty_per_change: float = 1.5
    max_iters: int = 300


class DispatchResponse(BaseModel):
    assignment: List[int]
    objective_cost: float
    solve_ms: float
    iterations: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "zones_loaded": len(_ZONES)}


@app.post("/dispatch", response_model=DispatchResponse)
def dispatch(req: DispatchRequest) -> DispatchResponse:
    if not req.orders or not req.vehicles:
        raise HTTPException(status_code=400, detail="orders and vehicles must be non-empty")

    zones = (
        _ZONES
        if _ZONES
        else sorted({o.origin_zone for o in req.orders} | {o.dest_zone for o in req.orders})
    )
    zone_to_idx, tt_matrix = build_zone_index_and_matrix(
        zones,
        lambda o, d, _t: lookup_travel_min(_OD_MAP, _FALLBACK, o, d),
        480.0,
    )
    default_z = 0

    cpp_orders = [
        fr.OrderInput(
            origin_idx=zone_to_idx.get(o.origin_zone, default_z),
            dest_idx=zone_to_idx.get(o.dest_zone, default_z),
            release_min=o.release_min,
            deadline_min=o.deadline_min,
            est_transit_min=o.est_transit_min,
        )
        for o in req.orders
    ]
    cpp_vehicles = [
        fr.VehicleInput(zone_idx=v.zone_idx, available_at_min=v.available_at_min)
        for v in req.vehicles
    ]
    prev_assign = [-1] * len(cpp_orders)

    res = fr.optimize_dispatch_cpp(
        num_zones=len(zones),
        tt_matrix=tt_matrix,
        orders=cpp_orders,
        vehicles=cpp_vehicles,
        prev_assignment=prev_assign,
        late_penalty_per_min=req.late_penalty_per_min,
        stability_penalty_per_change=req.stability_penalty_per_change,
        max_iters=req.max_iters,
    )
    return DispatchResponse(
        assignment=list(res.assignment),
        objective_cost=float(res.objective_cost),
        solve_ms=float(res.solve_ms),
        iterations=int(res.iterations),
    )