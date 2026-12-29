"""Submission-only predictors with chronological, completed-label training."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from pathlib import Path
import json
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
FIT_CUTOFF = pd.Timestamp("2020-07-01", tz="UTC")
TEST_CUTOFF = pd.Timestamp("2020-08-01", tz="UTC")


def features(jobs, fit):
    names, columns, categorical, mappings = [], [], [], {}
    for name in ("num_nodes_req", "num_cores_req", "num_gpus_req", "mem_req", "time_limit", "num_tasks"):
        columns.append(np.log1p(np.maximum(jobs[name].fillna(0).to_numpy(dtype=float), 0)))
        names.append("log1p_" + name)
        categorical.append(False)
    nodes = jobs.num_nodes_req.to_numpy()
    for name in ("num_cores_req", "num_gpus_req", "mem_req"):
        columns.append(np.log1p(np.maximum(jobs[name].fillna(0).to_numpy() / nodes, 0)))
        names.append(name + "_per_node")
        categorical.append(False)
    for name in ("user_id", "group_id", "partition", "qos"):
        keys = jobs.loc[fit, name].value_counts().head(120).index
        mapping = {str(key): i for i, key in enumerate(keys)}
        mappings[name] = mapping
        columns.append(jobs[name].astype(str).map(mapping).fillna(len(keys)).to_numpy())
        names.append(name)
        categorical.append(True)
    hour = jobs.submit_time.dt.hour + jobs.submit_time.dt.minute / 60
    for function, name in ((np.sin, "hour_sin"), (np.cos, "hour_cos")):
        columns.append(function(hour * 2 * np.pi / 24).to_numpy())
        names.append(name)
        categorical.append(False)
    columns.append(jobs.submit_time.dt.dayofweek.to_numpy())
    names.append("weekday")
    categorical.append(True)
    return np.column_stack(columns).astype(np.float32), names, categorical, mappings


def main():
    start = time.time()
    jobs = pd.read_parquet(ROOT / "data" / "jobs.parquet")
    jobs = jobs[jobs.usable].sort_values(["submit_time", "source_row"], kind="stable").reset_index(drop=True)
    fit = ((jobs.submit_time < FIT_CUTOFF) & (jobs.end_time < FIT_CUTOFF)).to_numpy()
    cal = ((jobs.submit_time >= FIT_CUTOFF) & (jobs.submit_time < TEST_CUTOFF)).to_numpy()
    test = (jobs.submit_time >= TEST_CUTOFF).to_numpy()
    X, names, categorical, mappings = features(jobs, fit)
    nodes = jobs.num_nodes_req.to_numpy(dtype=float)
    y = np.log1p(jobs.power_mean_w.to_numpy() / nodes)
    model = HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=23, max_bins=127,
        min_samples_leaf=50, l2_regularization=2., learning_rate=.08,
        categorical_features=categorical, early_stopping=False, random_state=20261014)
    with threadpool_limits(limits=4):
        model.fit(X[fit], y[fit])
        per_node = np.clip(np.expm1(model.predict(X)), 100, 2200)
    mu = per_node * nodes
    instantaneous_rms = np.sqrt((jobs.power_mean_w.to_numpy() - mu) ** 2 + jobs.power_std_w.to_numpy() ** 2) / nodes
    scale_model = HistGradientBoostingRegressor(max_iter=90, max_leaf_nodes=15, max_bins=127,
        min_samples_leaf=70, l2_regularization=3., learning_rate=.08,
        categorical_features=categorical, early_stopping=False, random_state=20261014)
    with threadpool_limits(limits=4):
        scale_model.fit(X[fit], np.log1p(instantaneous_rms[fit]))
        sigma = np.clip(np.expm1(scale_model.predict(X)), 35, 1800) * nodes
    # The runtime predictor is a diagnostic only; reservations use submitted limits.
    runtime_model = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15,
        max_bins=127, min_samples_leaf=70, categorical_features=categorical,
        early_stopping=False, random_state=20261014)
    with threadpool_limits(limits=4):
        runtime_model.fit(X[fit], np.log1p(jobs.run_time.to_numpy()[fit]))
        runtime_hat = np.expm1(runtime_model.predict(X))
    jobs["pred_mean_w"] = mu
    jobs["pred_sigma_w"] = sigma
    jobs["pred_runtime_s"] = runtime_hat
    jobs["role"] = np.where(test, "test", np.where(cal, "calibration", "training"))
    jobs["fit_label_available"] = fit
    jobs["low_power_flag"] = (per_node < np.median(per_node[fit])).astype(int)
    jobs.to_parquet(ROOT / "data" / "predictions.parquet", index=False)
    with (ROOT / "data" / "predictors.pkl").open("wb") as handle:
        pickle.dump({"mean": model, "scale": scale_model, "runtime": runtime_model,
                     "features": names, "mappings": mappings}, handle)
    summary = {
        "fit_label_cutoff_utc": str(FIT_CUTOFF), "test_cutoff_utc": str(TEST_CUTOFF),
        "feature_names": names, "training_role_rows": int((jobs.role == "training").sum()),
        "training_labels_available": int(fit.sum()), "calibration_rows": int(cal.sum()),
        "test_rows": int(test.sum()), "all_usable_rows": len(jobs),
        "late_training_labels_not_used": int(((jobs.role == "training") & ~fit).sum()),
        "low_power_threshold_w_per_node": float(np.median(per_node[fit])),
        "prediction_metrics": {}, "elapsed_s": time.time() - start,
    }
    for role in ("training", "calibration", "test"):
        m = (jobs.role == role).to_numpy()
        summary["prediction_metrics"][role] = {
            "mae_total_w": mean_absolute_error(jobs.power_mean_w[m], mu[m]),
            "mae_per_node_w": mean_absolute_error(jobs.power_mean_w[m] / nodes[m], per_node[m]),
            "r2_per_node": r2_score(jobs.power_mean_w[m] / nodes[m], per_node[m]),
            "median_predicted_per_node_w": float(np.median(per_node[m])),
        }
    (ROOT / "results" / "prediction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
