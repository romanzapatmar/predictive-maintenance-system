"""Two models: Remaining Useful Life (regression) + failure-within-N-cycles (classification)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_recall_fscore_support, roc_auc_score

from .features import build_features

HORIZON = 30      # "will fail within the next 30 cycles"
RUL_CAP = 125     # RUL is capped (common practice, e.g. NASA C-MAPSS): healthy machines are "125+"
SMOOTH = 5        # causal smoothing of predictions to avoid flicker


def alert_level(rul_pred: float, prob: float) -> str:
    if prob >= 0.5 or rul_pred <= 20:
        return "CRITICAL"
    if prob >= 0.2 or rul_pred <= 50:
        return "WARNING"
    return "HEALTHY"


class PredictiveModels:
    def __init__(self):
        self.reg = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=300, max_depth=5, random_state=42)
        self.clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=5, random_state=42)
        self.columns: list[str] = []

    def fit(self, df: pd.DataFrame) -> "PredictiveModels":
        X = build_features(df)
        self.columns = list(X.columns)
        self.reg.fit(X, df["rul"].clip(upper=RUL_CAP))
        self.clf.fit(X, (df["rul"] <= HORIZON).astype(int))
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Returns df copy + rul_pred, fail_prob, level (smoothed per machine)."""
        X = build_features(df)[self.columns]
        out = df.copy()
        out["rul_pred"] = np.clip(self.reg.predict(X), 0, RUL_CAP)
        out["fail_prob"] = self.clf.predict_proba(X)[:, 1]
        for col in ("rul_pred", "fail_prob"):
            out[col] = out.groupby("machine_id", sort=False)[col].transform(
                lambda s: s.rolling(SMOOTH, min_periods=1).mean()
            )
        out["level"] = [alert_level(r, p) for r, p in zip(out["rul_pred"], out["fail_prob"])]
        return out


def evaluate(models: PredictiveModels, train: pd.DataFrame, held_out: pd.DataFrame) -> dict:
    sc = models.score(held_out)
    y = held_out["rul"].clip(upper=RUL_CAP)
    near = held_out["rul"] <= 50

    # baseline: a model that only knows the machine's age (cycle count), no sensors
    base = HistGradientBoostingRegressor(max_iter=150, random_state=0).fit(
        train[["cycle"]], train["rul"].clip(upper=RUL_CAP)
    )
    base_rmse = float(np.sqrt(mean_squared_error(y, base.predict(held_out[["cycle"]]))))

    yc = (held_out["rul"] <= HORIZON).astype(int)
    pred_c = (sc["fail_prob"] >= 0.5).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(yc, pred_c, average="binary", zero_division=0)

    lead, false_alarm, missed = [], 0, 0
    for _, g in sc.groupby("machine_id"):
        hit = g[g["level"] == "CRITICAL"]
        if hit.empty:
            missed += 1
            continue
        first = hit.iloc[0]
        lead.append(float(first["rul"]))
        false_alarm += int(first["rul"] > 60)
    n = sc["machine_id"].nunique()

    return {
        "rul_rmse": round(float(np.sqrt(mean_squared_error(y, sc["rul_pred"]))), 2),
        "rul_mae": round(float(mean_absolute_error(y, sc["rul_pred"])), 2),
        "rul_rmse_last50": round(float(np.sqrt(mean_squared_error(y[near], sc.loc[near, "rul_pred"]))), 2),
        "baseline_age_only_rmse": round(base_rmse, 2),
        "clf_precision": round(float(p), 3),
        "clf_recall": round(float(r), 3),
        "clf_f1": round(float(f1), 3),
        "clf_roc_auc": round(float(roc_auc_score(yc, sc["fail_prob"])), 3),
        "avg_warning_lead_cycles": round(float(np.mean(lead)), 1) if lead else 0.0,
        "machines_missed": int(missed),
        "false_alarm_rate": round(false_alarm / n, 3),
        "eval_machines": int(n),
        "horizon_cycles": HORIZON,
    }
