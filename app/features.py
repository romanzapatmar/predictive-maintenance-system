"""Causal feature engineering (uses only current + past readings of a machine)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import SENSORS

BASE_N = 20  # first cycles define each machine's healthy baseline


def _machine_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("cycle")
    f = pd.DataFrame(index=g.index)
    f["cycle"] = g["cycle"].values
    pos = np.arange(len(g))
    for s in SENSORS:
        x = g[s].astype(float)
        exp = x.expanding().mean().values
        base = np.where(pos < BASE_N, exp, exp[min(BASE_N, len(g)) - 1])  # causal baseline
        dev = x.values - base
        dev_s = pd.Series(dev, index=g.index)
        r5 = dev_s.rolling(5, min_periods=1).mean()
        f[f"{s}_dev"] = dev
        f[f"{s}_r5"] = r5.values
        f[f"{s}_r15"] = dev_s.rolling(15, min_periods=1).mean().values
        f[f"{s}_std10"] = x.rolling(10, min_periods=2).std().fillna(0).values
        f[f"{s}_slope"] = (r5 - r5.shift(10)).fillna(0).values
    return f


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    parts = [_machine_features(g) for _, g in df.groupby("machine_id", sort=False)]
    return pd.concat(parts).loc[df.index]
