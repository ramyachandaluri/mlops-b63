"""Reproducible synthetic V1/V2 data generation for SET 07."""
import numpy as np
import pandas as pd
from src.config import RAW, INPUT_COLUMNS

def generate_version(n: int, seed: int, version: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Independent normalized draws a-h. Binary variables are Bernoulli(0.5).
    z = rng.uniform(0.0, 1.0, size=(n, 8))
    if version == "V2":
        z[:, 0] = rng.uniform(0.25, 1.0, n)  # a
        z[:, 1] = rng.uniform(0.25, 1.0, n)  # b
        z[:, 4] = rng.uniform(0.25, 1.0, n)  # e
        z[:, 2] = rng.uniform(0.0, 0.75, n)  # c
    # Binary inputs are explicitly Bernoulli(0.5).
    g = rng.binomial(1, 0.5, n)
    h = rng.binomial(1, 0.5, n)

    # Physical ranges; integer-valued fields are rounded.
    sessions = np.rint(20 + z[:, 0] * (1000 - 20)).astype(int)
    uplink = 10 + z[:, 1] * 90
    capacity = 100 + z[:, 2] * 900
    loss = z[:, 3] * 8
    background = z[:, 4] * 300
    ap_load = 10 + z[:, 5] * 90

    # Recompute normalized values from physical values, including rounded sessions.
    a = (sessions - 20) / 980
    b = (uplink - 10) / 90
    c = (capacity - 100) / 900
    d = loss / 8
    e = background / 300
    f = (ap_load - 10) / 90

    risk = (0.17*a + 0.15*b + 0.11*(1-c) + 0.15*d +
            0.10*e + 0.10*f + 0.07*(1-g) + 0.05*h + 0.16*a*b)
    noise = rng.normal(0.0, 0.09, n)  # independent per-record Gaussian noise
    y = ((risk + noise) >= 0.55).astype(int)

    return pd.DataFrame({
        "record_id": [f"{version}_{i+1:04d}" for i in range(n)],
        "concurrent_sessions": sessions,
        "uplink_utilization": uplink,
        "available_capacity": capacity,
        "packet_loss": loss,
        "background_traffic": background,
        "access_point_load": ap_load,
        "redundancy_available": g,
        "exam_session": h,
        "latency_breach": y
    })

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    v1 = generate_version(800, 42, "V1")
    v2 = generate_version(400, 43, "V2")
    v1.to_csv(RAW / "network_latency_v1.csv", index=False)
    v2.to_csv(RAW / "network_latency_v2.csv", index=False)
    print("Saved V1 (800) and V2 (400) datasets.")
    print("V1 target rate:", round(v1.latency_breach.mean(), 3))
    print("V2 target rate:", round(v2.latency_breach.mean(), 3))

if __name__ == "__main__":
    main()
