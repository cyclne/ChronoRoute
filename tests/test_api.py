from fastapi.testclient import TestClient
from chronoroute.api.app import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"


def test_dispatch_endpoint() -> None:
    payload = {
        "orders": [
            {
                "origin_zone": 161,
                "dest_zone": 237,
                "release_min": 540.0,
                "deadline_min": 570.0,
                "est_transit_min": 12.0,
            },
            {
                "origin_zone": 237,
                "dest_zone": 162,
                "release_min": 545.0,
                "deadline_min": 580.0,
                "est_transit_min": 10.0,
            },
        ],
        "vehicles": [
            {"zone_idx": 0, "available_at_min": 535.0},
            {"zone_idx": 1, "available_at_min": 540.0},
        ],
        "late_penalty_per_min": 2.0,
        "stability_penalty_per_change": 1.5,
        "max_iters": 100,
    }

    with TestClient(app) as client:
        res = client.post("/dispatch", json=payload)
        assert res.status_code == 200
        data = res.json()
        assert len(data["assignment"]) == 2
        assert all(v_idx in (0, 1) for v_idx in data["assignment"])
        assert data["solve_ms"] >= 0.0