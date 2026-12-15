"""
EpHod official-split re-evaluation for pHopt (AWP-Fusion).
Protocol: official train 7124 / val 760 / test 1971.
 - Train AWP module on official train, use official val for early stopping.
 - Extract weighted features, fit KNN(n_neighbors=10) on official train.
 - Optimize fusion weight w on official val.
 - Report R2/RMSE/MAE on official val (760) and official test (1971).
Reuses exactly the same functions as cross_validation.py so the comparison is faithful.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import argparse
import numpy as np
import pandas as pd
import torch
import gc
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

torch.set_num_threads(1)

_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_current_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from cross_validation import train_single_T, set_seed
from utils import optimize_fusion_weight, weighted_average
from model_AWP.utils import load_sequence_features, extract_weighted_features, load_pure_mean_features
from model_AWP.model import BalancedE2ERegressionNet


def read_fasta_ids(path):
    ids = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith(">"):
                ids.append(line[1:].split("|")[0].split()[0].strip())
    return ids


def metrics(y, p):
    return dict(r2=r2_score(y, p),
                rmse=float(np.sqrt(mean_squared_error(y, p))),
                mae=mean_absolute_error(y, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--official_dir", default="../data/official_split")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    target_col = "pHopt"
    data_dir = "../data/raw"
    feat_dir = "../data/processed"
    result_dir = "../results/official_split"
    os.makedirs(result_dir, exist_ok=True)

    train_feat = f"{feat_dir}/pH_sequence_train_feat"
    test_feat = f"{feat_dir}/pH_sequence_test_feat"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    official_train_ids = set(read_fasta_ids(os.path.join(args.official_dir, "phopt_training.fasta")))
    official_val_ids = set(read_fasta_ids(os.path.join(args.official_dir, "phopt_validation.fasta")))

    train_df_full = pd.read_csv(f"{data_dir}/train_pH.csv")
    test_df = pd.read_csv(f"{data_dir}/test_pH.csv")
    train_df_full["uniprot_id"] = train_df_full["uniprot_id"].astype(str).str.strip()
    test_df["uniprot_id"] = test_df["uniprot_id"].astype(str).str.strip()

    tr_df = train_df_full[train_df_full["uniprot_id"].isin(official_train_ids)].reset_index(drop=True)
    va_df = train_df_full[train_df_full["uniprot_id"].isin(official_val_ids)].reset_index(drop=True)
    print(f"Official train={len(tr_df)}, val={len(va_df)}, test={len(test_df)}")

    y_tr = tr_df[target_col].values
    y_va = va_df[target_col].values
    y_te = test_df[target_col].values

    print("Loading features (official train/val/test)...")
    X_tr_seq = load_sequence_features(tr_df, train_feat)
    X_va_seq = load_sequence_features(va_df, train_feat)
    X_te_seq = load_sequence_features(test_df, test_feat)
    X_tr_mean = load_pure_mean_features(tr_df, train_feat)
    X_va_mean = load_pure_mean_features(va_df, train_feat)
    X_te_mean = load_pure_mean_features(test_df, test_feat)

    print(f"Training AWP on official train with T={args.T} (early stop on official val)...")
    best_state, best_val_r2 = train_single_T(X_tr_seq, y_tr, X_va_seq, y_va, device, args.T)
    print(f"  AWP best official-val R2 (pre-KNN) = {best_val_r2:.4f}")

    model = BalancedE2ERegressionNet(
        input_dim=1280, pool_hidden=32, head_hidden=128, dropout=0.6,
        temperature=args.T, num_layers=2
    ).to(device)
    model.load_state_dict(best_state)
    model.eval()

    print("Extracting weighted features...")
    X_tr_w, _ = extract_weighted_features(model, X_tr_seq, device)
    X_va_w, _ = extract_weighted_features(model, X_va_seq, device)
    X_te_w, _ = extract_weighted_features(model, X_te_seq, device)

    # KNN on weighted features
    scaler_w = StandardScaler()
    knn_w = KNeighborsRegressor(n_neighbors=10, weights="distance", n_jobs=1).fit(
        scaler_w.fit_transform(X_tr_w), y_tr)
    pw_va = knn_w.predict(scaler_w.transform(X_va_w))
    pw_te = knn_w.predict(scaler_w.transform(X_te_w))

    # KNN on mean features
    scaler_m = StandardScaler()
    knn_m = KNeighborsRegressor(n_neighbors=10, weights="distance", n_jobs=1).fit(
        scaler_m.fit_transform(X_tr_mean), y_tr)
    pm_va = knn_m.predict(scaler_m.transform(X_va_mean))
    pm_te = knn_m.predict(scaler_m.transform(X_te_mean))

    # Fusion weight optimized on official val
    w_opt = optimize_fusion_weight(pm_va, pw_va, y_va)
    pred_va = weighted_average(pm_va, pw_va, w_opt)
    pred_te = weighted_average(pm_te, pw_te, w_opt)

    m_va = metrics(y_va, pred_va)
    m_te = metrics(y_te, pred_te)
    print("\n" + "=" * 60)
    print(f"EpHod OFFICIAL SPLIT | T={args.T} | fusion w={w_opt:.4f}")
    print(f"  Official VAL  (n={len(y_va)}): R2={m_va['r2']:.4f} RMSE={m_va['rmse']:.4f} MAE={m_va['mae']:.4f}")
    print(f"  Official TEST (n={len(y_te)}): R2={m_te['r2']:.4f} RMSE={m_te['rmse']:.4f} MAE={m_te['mae']:.4f}")
    print("=" * 60)

    out = pd.DataFrame([
        dict(split="official_val", n=len(y_va), T=args.T, w=w_opt, **m_va),
        dict(split="official_test", n=len(y_te), T=args.T, w=w_opt, **m_te),
    ])
    out.to_csv(f"{result_dir}/pH_official_split_T{args.T}.csv", index=False)
    print(f"Saved -> {result_dir}/pH_official_split_T{args.T}.csv")

    # also dump test predictions for reference
    pd.DataFrame(dict(uniprot_id=test_df["uniprot_id"].values,
                      true_value=np.round(y_te, 3),
                      pred=np.round(pred_te, 3))).to_csv(
        f"{result_dir}/pH_official_split_test_pred_T{args.T}.csv", index=False)

    del model, X_tr_seq, X_va_seq, X_te_seq, X_tr_w, X_va_w, X_te_w
    del knn_w, knn_m, scaler_w, scaler_m
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
