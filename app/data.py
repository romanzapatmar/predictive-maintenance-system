"""Simulated run-to-failure sensor data for industrial machines (motors / pumps).

Each machine runs healthy for most of its life, then degrades until it fails.
Degradation shows up as rising temperature, vibration and current, and falling
pressure and rpm. Every machine has its own baseline offsets and degradation
strength, and a cyclic operating load acts as a confounder - like real plants.

Bring your own data: any DataFrame with columns
    machine_id, cycle, temperature, vibration, pressure, rpm, current, load, rul
(rul = cycles left until failure, only needed for training/evaluation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SENSORS = ["temperature", "vibration", "pressure", "rpm", "current", "load"]


def generate_machine(machine_id: str, rng: np.random.Generator, life: int | None = None) -> pd.DataFrame:
    life = int(rng.integers(170, 360)) if life is None else life
    t = np.arange(1, life + 1)
    onset = max(40, life - int(rng.integers(70, 130)))
    d = np.clip((t - onset) / (life - onset), 0, 1) ** 2        # 0 healthy -> 1 failure
    k = rng.uniform(0.7, 1.3)                                    # degradation strength
    load = 75 + 22 * np.sin(2 * np.pi * t / rng.uniform(30, 60) + rng.uniform(0, 6.28)) + rng.normal(0, 2, life)
    lf = (load - 75) / 100                                       # load deviation, fraction

    temp = 70 + rng.normal(0, 3) + 40 * lf + 28 * k * d + rng.normal(0, 1.2, life)
    vib = 2.0 + rng.normal(0, 0.2) + 0.8 * lf + 4.5 * k * d + rng.normal(0, 0.2, life) * (1 + d)
    pres = 100 + rng.normal(0, 2) - 20 * k * d + rng.normal(0, 1.2, life)
    rpm = 1500 + rng.normal(0, 25) - 120 * lf - 90 * k * d + rng.normal(0, 8, life)
    cur = 12 + rng.normal(0, 0.5) + 6 * lf + 4.5 * k * d + rng.normal(0, 0.3, life)

    return pd.DataFrame({
        "machine_id": machine_id, "cycle": t,
        "temperature": temp, "vibration": vib, "pressure": pres,
        "rpm": rpm, "current": cur, "load": load,
        "rul": life - t,
    })


def generate_fleet(n_machines: int = 150, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.concat(
        [generate_machine(f"M-{i + 1:03d}", rng) for i in range(n_machines)], ignore_index=True
    )
