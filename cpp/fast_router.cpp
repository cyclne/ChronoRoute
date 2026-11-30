#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

namespace nb = nanobind;

struct OrderInput {
    int origin_idx;
    int dest_idx;
    double release_min;
    double deadline_min;
    double est_transit_min;
};

struct VehicleInput {
    int zone_idx;
    double available_at_min;
};

struct RouterResult {
    std::vector<int> assignment;  // vehicle index per order, or -1 if unassigned
    double objective_cost;
    double solve_ms;
    int iterations;
};

namespace {

inline double lookup_tt(
    const std::vector<double>& tt_matrix,
    int num_zones,
    int from_z,
    int to_z
) {
    if (from_z < 0 || to_z < 0 || from_z >= num_zones || to_z >= num_zones) {
        return 5.0;
    }
    return tt_matrix[static_cast<std::size_t>(from_z) * num_zones + to_z];
}

double evaluate_routes(
    int num_zones,
    const std::vector<double>& tt_matrix,
    const std::vector<OrderInput>& orders,
    const std::vector<VehicleInput>& vehicles,
    const std::vector<std::vector<int>>& routes,
    const std::vector<int>& prev_assignment,
    double late_penalty_per_min,
    double stability_penalty_per_change
) {
    const int n_orders = static_cast<int>(orders.size());
    const int n_veh = static_cast<int>(vehicles.size());
    double total_cost = 0.0;

    std::vector<int> current_assign(n_orders, -1);

    for (int v = 0; v < n_veh; ++v) {
        double cur_time = vehicles[v].available_at_min;
        int cur_zone = vehicles[v].zone_idx;

        for (int idx : routes[v]) {
            current_assign[idx] = v;
            const OrderInput& ord = orders[idx];

            double deadhead = (cur_zone == ord.origin_idx)
                                  ? 0.0
                                  : lookup_tt(tt_matrix, num_zones, cur_zone, ord.origin_idx);
            double start_t = std::max(cur_time + deadhead, ord.release_min);
            double finish_t = start_t + ord.est_transit_min;

            double drive_added = deadhead + ord.est_transit_min;
            double late_min = std::max(0.0, finish_t - ord.deadline_min);

            total_cost += drive_added + late_penalty_per_min * late_min;

            cur_time = finish_t;
            cur_zone = ord.dest_idx;
        }
    }

    if (stability_penalty_per_change > 0.0 && !prev_assignment.empty()) {
        for (int i = 0; i < n_orders; ++i) {
            if (prev_assignment[i] >= 0 && current_assign[i] != prev_assignment[i]) {
                total_cost += stability_penalty_per_change;
            }
        }
    }

    return total_cost;
}

}  // namespace

RouterResult optimize_dispatch_cpp(
    int num_zones,
    const std::vector<double>& tt_matrix,
    const std::vector<OrderInput>& orders,
    const std::vector<VehicleInput>& vehicles,
    const std::vector<int>& prev_assignment,
    double late_penalty_per_min = 2.0,
    double stability_penalty_per_change = 1.5,
    int max_iters = 500
) {
    auto t0 = std::chrono::steady_clock::now();

    const int n_orders = static_cast<int>(orders.size());
    const int n_veh = static_cast<int>(vehicles.size());
    std::vector<std::vector<int>> routes(n_veh);

    // 1. Greedy constructive insertion by earliest deadline
    std::vector<int> order_indices(n_orders);
    for (int i = 0; i < n_orders; ++i) {
        order_indices[i] = i;
    }
    std::sort(order_indices.begin(), order_indices.end(), [&](int a, int b) {
        return orders[a].deadline_min < orders[b].deadline_min;
    });

    for (int ord_idx : order_indices) {
        int best_v = 0;
        double best_delta = std::numeric_limits<double>::infinity();

        for (int v = 0; v < n_veh; ++v) {
            routes[v].push_back(ord_idx);
            double c = evaluate_routes(
                num_zones, tt_matrix, orders, vehicles, routes,
                prev_assignment, late_penalty_per_min, stability_penalty_per_change
            );
            routes[v].pop_back();
            if (c < best_delta) {
                best_delta = c;
                best_v = v;
            }
        }
        routes[best_v].push_back(ord_idx);
    }

    double best_cost = evaluate_routes(
        num_zones, tt_matrix, orders, vehicles, routes,
        prev_assignment, late_penalty_per_min, stability_penalty_per_change
    );

    // 2. Relocate & swap local search
    int iters = 0;
    for (; iters < max_iters; ++iters) {
        bool improved = false;

        // Relocate move: move last/any order from vehicle v1 to vehicle v2
        for (int v1 = 0; v1 < n_veh && !improved; ++v1) {
            for (std::size_t pos1 = 0; pos1 < routes[v1].size() && !improved; ++pos1) {
                int moved_ord = routes[v1][pos1];
                routes[v1].erase(routes[v1].begin() + static_cast<long>(pos1));

                for (int v2 = 0; v2 < n_veh && !improved; ++v2) {
                    if (v1 == v2) continue;
                    for (std::size_t pos2 = 0; pos2 <= routes[v2].size(); ++pos2) {
                        routes[v2].insert(routes[v2].begin() + static_cast<long>(pos2), moved_ord);
                        double cand = evaluate_routes(
                            num_zones, tt_matrix, orders, vehicles, routes,
                            prev_assignment, late_penalty_per_min, stability_penalty_per_change
                        );
                        if (cand + 1e-6 < best_cost) {
                            best_cost = cand;
                            improved = true;
                            break;
                        }
                        routes[v2].erase(routes[v2].begin() + static_cast<long>(pos2));
                    }
                }

                if (!improved) {
                    routes[v1].insert(routes[v1].begin() + static_cast<long>(pos1), moved_ord);
                }
            }
        }

        // Swap move between two orders across different vehicles
        for (int v1 = 0; v1 < n_veh && !improved; ++v1) {
            for (std::size_t p1 = 0; p1 < routes[v1].size() && !improved; ++p1) {
                for (int v2 = v1 + 1; v2 < n_veh && !improved; ++v2) {
                    for (std::size_t p2 = 0; p2 < routes[v2].size(); ++p2) {
                        std::swap(routes[v1][p1], routes[v2][p2]);
                        double cand = evaluate_routes(
                            num_zones, tt_matrix, orders, vehicles, routes,
                            prev_assignment, late_penalty_per_min, stability_penalty_per_change
                        );
                        if (cand + 1e-6 < best_cost) {
                            best_cost = cand;
                            improved = true;
                            break;
                        }
                        std::swap(routes[v1][p1], routes[v2][p2]);
                    }
                }
            }
        }

        if (!improved) {
            break;
        }
    }

    std::vector<int> assignment(n_orders, -1);
    for (int v = 0; v < n_veh; ++v) {
        for (int ord_idx : routes[v]) {
            assignment[ord_idx] = v;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return RouterResult{
        std::move(assignment),
        best_cost,
        elapsed_ms,
        iters
    };
}

NB_MODULE(_fast_router, m) {
    m.doc() = "Fast C++ local-search dispatch & stability-aware re-optimizer";

    nb::class_<OrderInput>(m, "OrderInput")
        .def(nb::init<int, int, double, double, double>(),
             nb::arg("origin_idx"),
             nb::arg("dest_idx"),
             nb::arg("release_min"),
             nb::arg("deadline_min"),
             nb::arg("est_transit_min"))
        .def_rw("origin_idx", &OrderInput::origin_idx)
        .def_rw("dest_idx", &OrderInput::dest_idx)
        .def_rw("release_min", &OrderInput::release_min)
        .def_rw("deadline_min", &OrderInput::deadline_min)
        .def_rw("est_transit_min", &OrderInput::est_transit_min);

    nb::class_<VehicleInput>(m, "VehicleInput")
        .def(nb::init<int, double>(),
             nb::arg("zone_idx"),
             nb::arg("available_at_min"))
        .def_rw("zone_idx", &VehicleInput::zone_idx)
        .def_rw("available_at_min", &VehicleInput::available_at_min);

    nb::class_<RouterResult>(m, "RouterResult")
        .def_ro("assignment", &RouterResult::assignment)
        .def_ro("objective_cost", &RouterResult::objective_cost)
        .def_ro("solve_ms", &RouterResult::solve_ms)
        .def_ro("iterations", &RouterResult::iterations);

    m.def(
        "optimize_dispatch_cpp",
        &optimize_dispatch_cpp,
        nb::arg("num_zones"),
        nb::arg("tt_matrix"),
        nb::arg("orders"),
        nb::arg("vehicles"),
        nb::arg("prev_assignment"),
        nb::arg("late_penalty_per_min") = 2.0,
        nb::arg("stability_penalty_per_change") = 1.5,
        nb::arg("max_iters") = 500
    );
}