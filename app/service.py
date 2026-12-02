"""Trains models at startup and runs a live fleet simulation on held-out machines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import SENSORS, generate_fleet, generate_machine
from .models import PredictiveModels, evaluate

N_TRAIN, N_EVAL, N_LIVE = 100, 38, 12
MIN_PREDICT_READINGS = 30


def _recommendation(level: str, rul: float) -> str:
    n = max(int(round(rul)), 1)
    return {
        "CRITICAL": f"Stop and inspect - est. {n} cycles left",
        "WARNING": f"Schedule maintenance within ~{n} cycles",
        "HEALTHY": "No action needed",
        "FAILED": "Failure occurred - repair / replace",
    }[level]


class MaintenanceService:
    def __init__(self, seed: int = 7):
        self.seed = seed
        self.models: PredictiveModels | None = None
        self.metrics: dict = {}
        self.live: dict[str, dict] = {}
        self._renewals = 0

    def load(self):
        fleet = generate_fleet(N_TRAIN + N_EVAL + N_LIVE, self.seed)
        ids = list(fleet["machine_id"].unique())
        train = fleet[fleet.machine_id.isin(ids[:N_TRAIN])].reset_index(drop=True)
        held = fleet[fleet.machine_id.isin(ids[N_TRAIN:N_TRAIN + N_EVAL])].reset_index(drop=True)
        live = fleet[fleet.machine_id.isin(ids[N_TRAIN + N_EVAL:])]

        self.models = PredictiveModels().fit(train)
        self.metrics = evaluate(self.models, train, held)

        rng = np.random.default_rng(self.seed + 1)
        for mid, g in live.groupby("machine_id"):
            g = g.reset_index(drop=True)
            self.live[mid] = {
                "df": self.models.score(g),
                "ptr": int(len(g) * rng.uniform(0.5, 0.95)),
            }
        return self

    # ---- fleet simulation -------------------------------------------------
    def _status(self, mid: str) -> dict:
        m = self.live[mid]
        row = m["df"].iloc[m["ptr"]]
        failed = m["ptr"] >= len(m["df"]) - 1
        level = "FAILED" if failed else row["level"]
        return {
            "machine_id": mid,
            "cycle": int(row["cycle"]),
            "status": level,
            "rul_pred": round(float(row["rul_pred"]), 1),
            "fail_prob": round(float(row["fail_prob"]), 3),
            "health": int(round(100 * (1 - row["fail_prob"]))),
            "temperature": round(float(row["temperature"]), 1),
            "vibration": round(float(row["vibration"]), 2),
            "recommendation": _recommendation(level, row["rul_pred"]),
        }

    def fleet(self) -> dict:
        rows = [self._status(m) for m in self.live]
        order = {"FAILED": 0, "CRITICAL": 1, "WARNING": 2, "HEALTHY": 3}
        rows.sort(key=lambda r: (order[r["status"]], r["rul_pred"]))
        counts = {k: sum(r["status"] == k for r in rows) for k in order}
        return {"summary": counts, "machines": rows}

    def machine(self, mid: str, points: int = 150) -> dict:
        m = self.live[mid]
        d = m["df"].iloc[: m["ptr"] + 1]
        shown = d.tail(points)
        crit = d[d["level"] == "CRITICAL"]
        warn = d[d["level"].isin(["WARNING", "CRITICAL"])]
        return {
            "status": self._status(mid),
            "first_warning_cycle": int(warn["cycle"].iloc[0]) if len(warn) else None,
            "first_critical_cycle": int(crit["cycle"].iloc[0]) if len(crit) else None,
            "cycles": shown["cycle"].tolist(),
            "rul_pred": shown["rul_pred"].round(1).tolist(),
            "rul_actual": shown["rul"].clip(upper=125).tolist(),
            "fail_prob": shown["fail_prob"].round(3).tolist(),
            "sensors": {s: shown[s].round(2).tolist() for s in SENSORS},
        }

    def tick(self, steps: int = 10):
        for m in self.live.values():
            m["ptr"] = min(m["ptr"] + steps, len(m["df"]) - 1)
        return self.fleet()

    def reset(self):
        rng = np.random.default_rng(self.seed + 100 + self._renewals)
        self._renewals += 1
        for m in self.live.values():
            m["ptr"] = int(len(m["df"]) * rng.uniform(0.5, 0.95))
        return self.fleet()

    def maintain(self, mid: str):
        """Maintenance performed -> machine is renewed with a fresh simulated life."""
        self._renewals += 1
        rng = np.random.default_rng(self.seed + 1000 + self._renewals)
        new = generate_machine(mid, rng)
        self.live[mid] = {"df": self.models.score(new), "ptr": 30}
        return self._status(mid)

    # ---- ad-hoc prediction from raw sensor history ---------------------------
    def predict(self, readings: list[dict]) -> dict:
        df = pd.DataFrame(readings)[SENSORS].astype(float)
        df.insert(0, "cycle", np.arange(1, len(df) + 1))
        df.insert(0, "machine_id", "custom")
        row = self.models.score(df).iloc[-1]
        return {
            "rul_pred": round(float(row["rul_pred"]), 1),
            "fail_prob": round(float(row["fail_prob"]), 3),
            "level": row["level"],
            "recommendation": _recommendation(row["level"], row["rul_pred"]),
        }
