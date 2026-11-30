from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class DeliveryOrder:
    order_id: int
    origin_zone: int
    dest_zone: int
    release_min: float       # Minute of day when order enters system
    deadline_min: float      # Hard SLA target delivery minute
    actual_transit_min: float  # Ground-truth travel time from real NYC trip


@dataclass
class VehicleState:
    vehicle_id: int
    current_zone: int
    available_at_min: float = 480.0  # Starts shift at 08:00 (480 min)
    completed_orders: List[int] = field(default_factory=list)
    total_drive_min: float = 0.0
    total_late_min: float = 0.0
    sla_violations: int = 0