from dataclasses import dataclass
import time
from typing import Callable, Dict, List, Tuple
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from chronoroute.sim.models import DeliveryOrder, VehicleState

TravelTimeFn = Callable[[int, int, float], float]
# Signature: (origin_zone, dest_zone, departure_min_of_day) -> predicted_minutes


@dataclass
class PlannedAssignment:
    vehicle_id: int
    ordered_indices: List[int]  # Indices into the `orders` batch


def solve_vrptw_batch(
    orders: List[DeliveryOrder],
    vehicles: List[VehicleState],
    travel_fn: TravelTimeFn,
    late_penalty_per_min: float = 2.0,
    time_limit_ms: int = 200,
) -> Tuple[List[PlannedAssignment], float]:
    """
    Solves a pickup-to-delivery-style batch sequencing/routing problem over active orders
    and current vehicle states using OR-Tools RoutingModel.
    Returns (assignments, solve_time_ms).
    """
    t0 = time.perf_counter()
    n_orders = len(orders)
    n_vehicles = len(vehicles)

    if n_orders == 0:
        return [], 0.0

    # Nodes:
    # 0 .. n_orders - 1        -> order service nodes (order i)
    # n_orders .. n_orders+K-1 -> vehicle start nodes (vehicle k)
    # n_orders+K               -> dummy end depot (0 cost/time)
    end_node = n_orders + n_vehicles
    num_nodes = n_orders + n_vehicles + 1

    starts = [n_orders + k for k in range(n_vehicles)]
    ends = [end_node for _ in range(n_vehicles)]

    manager = pywrapcp.RoutingIndexManager(num_nodes, n_vehicles, starts, ends)
    routing = pywrapcp.RoutingModel(manager)

    # Helper to map routing node -> (zone, release_time_or_avail, is_order)
    def node_zone(node: int) -> int:
        if node < n_orders:
            return orders[node].dest_zone
        if node < end_node:
            return vehicles[node - n_orders].current_zone
        return 0

    def node_earliest(node: int) -> int:
        if node < n_orders:
            return int(round(orders[node].release_min))
        if node < end_node:
            return int(round(vehicles[node - n_orders].available_at_min))
        return 0

    # Time / travel callback (in integer minutes)
    def transit_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        if to_node == end_node or from_node == end_node:
            return 0
        dep_min = float(node_earliest(from_node))
        if to_node < n_orders:
            # Travel from current/prev location to order's origin_zone, then execute order transit
            z_from = node_zone(from_node)
            z_orig = orders[to_node].origin_zone
            z_dest = orders[to_node].dest_zone
            deadhead = travel_fn(z_from, z_orig, dep_min)
            service = travel_fn(z_orig, z_dest, dep_min + deadhead)
            return max(1, int(round(deadhead + service)))
        return 0

    transit_cb_idx = routing.RegisterTransitCallback(transit_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    # Add Time dimension so we can track arrival times & penalize lateness past deadline_min
    horizon = 2000
    routing.AddDimension(
        transit_cb_idx,
        horizon,  # slack / waiting capacity
        horizon,  # max time per vehicle
        False,    # don't force start cumvar to 0
        "Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")

    for k in range(n_vehicles):
        start_idx = routing.Start(k)
        avail = int(round(vehicles[k].available_at_min))
        time_dim.CumulVar(start_idx).SetRange(avail, horizon)

    for i in range(n_orders):
        idx = manager.NodeToIndex(i)
        rel = int(round(orders[i].release_min))
        deadline = int(round(orders[i].deadline_min))
        time_dim.CumulVar(idx).SetMin(rel)
        # Soft upper bound on deadline via penalty
        late_coef = max(1, int(round(late_penalty_per_min * 10)))
        time_dim.SetCumulVarSoftUpperBound(idx, deadline, late_coef)

    # Allow dropping an order only with a high penalty if infeasible
    drop_penalty = 50_000
    for i in range(n_orders):
        routing.AddDisjunction([manager.NodeToIndex(i)], drop_penalty)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_params.time_limit.FromMilliseconds(time_limit_ms)

    solution = routing.SolveWithParameters(search_params)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    assignments: List[PlannedAssignment] = []
    if solution is None:
        return assignments, round(solve_ms, 3)

    for k in range(n_vehicles):
        index = routing.Start(k)
        seq: List[int] = []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            if node < n_orders:
                seq.append(node)
            index = solution.Value(routing.NextVar(index))
        assignments.append(PlannedAssignment(vehicle_id=vehicles[k].vehicle_id, ordered_indices=seq))

    return assignments, round(solve_ms, 3)