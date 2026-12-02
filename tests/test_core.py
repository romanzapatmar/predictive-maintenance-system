import numpy as np

from app.data import SENSORS, generate_fleet
from app.features import build_features
from app.models import PredictiveModels, alert_level, evaluate
from app.service import MaintenanceService


def test_data_is_run_to_failure():
    df = generate_fleet(5, seed=1)
    for _, g in df.groupby("machine_id"):
        assert g["rul"].iloc[-1] == 0 and g["rul"].is_monotonic_decreasing


def test_features_are_causal_and_complete():
    df = generate_fleet(3, seed=2)
    X = build_features(df)
    assert not X.isna().any().any() and len(X) == len(df)
    # changing the future must not change earlier features
    g = df[df.machine_id == "M-001"].copy()
    before = build_features(g).iloc[:100]
    g.loc[g.index[150:], "vibration"] += 50
    after = build_features(g).iloc[:100]
    assert np.allclose(before.values, after.values)


def test_alert_levels():
    assert alert_level(120, 0.0) == "HEALTHY"
    assert alert_level(40, 0.0) == "WARNING"
    assert alert_level(100, 0.6) == "CRITICAL"


def test_models_beat_age_only_baseline():
    fleet = generate_fleet(60, seed=3)
    ids = fleet.machine_id.unique()
    tr, ho = fleet[fleet.machine_id.isin(ids[:45])], fleet[fleet.machine_id.isin(ids[45:])]
    tr, ho = tr.reset_index(drop=True), ho.reset_index(drop=True)
    m = PredictiveModels().fit(tr)
    res = evaluate(m, tr, ho)
    assert res["rul_rmse"] < res["baseline_age_only_rmse"]
    assert res["clf_roc_auc"] > 0.9


def test_service_flow():
    svc = MaintenanceService().load()
    f = svc.fleet()
    assert sum(f["summary"].values()) == len(f["machines"])
    mid = f["machines"][0]["machine_id"]
    svc.tick(500)
    assert svc.fleet()["summary"]["FAILED"] == len(f["machines"])  # all run to failure
    assert svc.maintain(mid)["status"] == "HEALTHY"
    hist = svc.live[mid]["df"][SENSORS].iloc[:80].to_dict("records")
    assert svc.predict(hist)["level"] == "HEALTHY"
