from dataclasses import dataclass
from typing import List
import numpy as np
from chronoroute.sim.models import VehicleState


@dataclass
class SimulationKPIs:
    policy_name: str
    day: str
    num_orders: int
    total_drive_min: float
    total_late_min: float
    sla_violation_rate: float   # Fraction of orders delivered after deadline_min
    total_cost: float           # drive_min + late_penalty_weight * late_min
    solve_p50_ms: float
    solve_p95_ms: float


def compute_kpis(
    policy_name: str,
    day: str,
    num_orders: int,
    vehicles: List[VehicleState],
    solve_latencies_ms: List[float],
    late_penalty_weight: float = 2.0,
) -> SimulationKPIs:
    total_drive = sum(v.total_drive_min for v in vehicles)
    total_late = sum(v.total_late_min for v in vehicles)
    violations = sum(v.sla_violations for v in vehicles)
    lat_arr = np.array(solve_latencies_ms, dtype=float) if solve_latencies_ms else np.array([0.0])

    return SimulationKPIs(
        policy_name=policy_name,
        day=day,
        num_orders=num_orders,
        total_drive_min=round(total_drive, 2),
        total_late_min=round(total_late, 2),
        sla_violation_rate=round(violations / max(num_orders, 1), 4),
        total_cost=round(total_drive + late_penalty_weight * total_late, 2),
        solve_p50_ms=round(float(np.percentile(lat_arr, 50)), 4),
        solve_p95_ms=round(float(np.percentile(lat_arr, 95)), 4),
    )