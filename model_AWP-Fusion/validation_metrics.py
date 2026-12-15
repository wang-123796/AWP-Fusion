"""Compute validation-set R2/RMSE/MAE for AWP-Fusion (all three tasks).

This script reproduces the stratified 15% split (seed=42) used for early stopping
and hyperparameter tuning, and evaluates the fused predictions on that validation
set using the already-trained task weights and the same feature files. No retraining
is performed. The KNN tuning and fusion-weight optimisation follow
KNNExperiment.run() exactly.

Usage (from model_AWP-Fusion dir):
  python validation_metrics.py --task pH --best_T 1.0 --seed 42
  python validation_metrics.py --task Tm --best_T 0.4 --seed 42
  python validation_metrics.py --task Topt --best_T 0.5 --seed 42
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_current_dir)
for p in (_current_dir, _project_root):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils import weighted_average, load_balanced_model
from model_AWP.utils import load_sequence_features, extract_weighted_features, load_pure_mean_features
from model_AWP.model import BalancedE2ERegressionNet


def optimize_fusion_weight(pred1, pred2, y_true):
    f = lambda w: mean_squared_error(y_true, w * pred1 + (1 - w) * pred2)
    return minimize_scalar(f, bounds=(0, 1), method="bounded").x


def train_knn_with_tuning(X_train, y_train, X_val, y_val):
    best_k, best_r2 = 5, -np.inf
    for k in [1, 3, 5, 7, 10, 15, 20]:
        knn = KNeighborsRegressor(n_neighbors=k, weights="distance", n_jobs=-1)
        knn.fit(X_train, y_train)
        r2 = r2_score(y_val, knn.predict(X_val))
        if r2 > best_r2:
            best_r2, best_k = r2, k
    knn = KNeighborsRegressor(n_neighbors=best_k, weights="distance", n_jobs=-1)
    knn.fit(X_train, y_train)
    return knn, best_k


def metrics(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def main(task, best_T, seed, result_dir):
    target_col = {"pH": "pHopt", "Tm": "tm", "Topt": "topt"}[task]
    data_dir = os.path.join(_project_root, "data", "raw")
    feat_dir = os.path.join(_project_root, "data", "processed")
    weight_dir = os.path.join(_project_root, "data", "weights")

    train_df = pd.read_csv(os.path.join(data_dir, f"train_{task}.csv"))
    train_feat = os.path.join(feat_dir, f"{task}_sequence_train_feat")
    weight_path = os.path.join(weight_dir, f"{task}_T{best_T}.pt")

    # Exact same split used in original code for early stopping / tuning
    tr_df, val_df = train_test_split(train_df, test_size=0.15, random_state=seed)
    y_tr = tr_df[target_col].values
    y_val = val_df[target_col].values
    tr_idx, val_idx = tr_df.index, val_df.index
    print(f"[{task}] train={len(tr_df)}, val={len(val_df)}, seed={seed}")

    X_seq = load_sequence_features(train_df, train_feat)
    X_mean = load_pure_mean_features(train_df, train_feat)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weight_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"]
    T = ckpt.get("best_T", best_T)
    model = BalancedE2ERegressionNet(
        input_dim=1280, pool_hidden=32, head_hidden=128, dropout=0.6, temperature=T
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    X_weighted, _ = extract_weighted_features(model, X_seq, device)

    # AWP (weighted) branch
    s_w = StandardScaler()
    Xtr_w = s_w.fit_transform(X_weighted[tr_idx])
    Xval_w = s_w.transform(X_weighted[val_idx])
    knn_w, k_w = train_knn_with_tuning(Xtr_w, y_tr, Xval_w, y_val)
    pred_w_val = knn_w.predict(Xval_w)

    # Mean-pooling branch
    s_m = StandardScaler()
    Xtr_m = s_m.fit_transform(X_mean[tr_idx])
    Xval_m = s_m.transform(X_mean[val_idx])
    knn_m, k_m = train_knn_with_tuning(Xtr_m, y_tr, Xval_m, y_val)
    pred_m_val = knn_m.predict(Xval_m)

    w_opt = optimize_fusion_weight(pred_m_val, pred_w_val, y_val)
    pred_fusion_val = weighted_average(pred_m_val, pred_w_val, w_opt)

    res = {
        "task": task,
        "seed": seed,
        "T": T,
        "k_weighted": k_w,
        "k_mean": k_m,
        "fusion_weight_alpha": w_opt,
        **metrics(y_val, pred_fusion_val),
    }
    print(f"[{task}] VALIDATION metrics: R2={res['R2']:.4f}, RMSE={res['RMSE']:.4f}, MAE={res['MAE']:.4f}, alpha={w_opt:.4f}")

    os.makedirs(result_dir, exist_ok=True)
    out = os.path.join(result_dir, "validation_metrics.csv")
    write_header = not os.path.exists(out)
    pd.DataFrame([res]).to_csv(out, mode="a", header=write_header, index=False)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["pH", "Tm", "Topt"], required=True)
    ap.add_argument("--best_T", type=float, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--result_dir", default=None)
    args = ap.parse_args()
    rd = args.result_dir or os.path.join(_project_root, "results", "validation")
    main(args.task, args.best_T, args.seed, rd)
