"""
EpHod OFFICIAL split evaluation of AWP-Fusion over 5 independent seeds.

Protocol (identical to official_split_eval.py except that the training seed is
no longer hard-coded to 42):
  - official train 7124 / val 760 / test 1971
  - AWP module trained on official train, early-stopped on official val
  - KNN(n_neighbors=10) on weighted + mean features fit on official train
  - fusion weight w optimized on official val
  - R2/RMSE/MAE reported on official val (760) and official test (1971)

NOTE: the original cross_validation.train_single_T() calls set_seed(42)
internally, so passing --seed to official_split_eval.py has no effect on
training. This script re-implements train_single_T with a seed argument;
every other line is identical to the original implementation.

Usage (from model_AWP-Fusion/):
  CUDA_VISIBLE_DEVICES=1 python -u official_split_eval_5seed.py --T 1.0 \
      --seeds 42,123,456,789,1011 --official_dir ../data/official_split
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import gc
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

torch.set_num_threads(1)

_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_current_dir)
for p in (_project_root, _current_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

from cross_validation import set_seed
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
    return dict(r2=float(r2_score(y, p)),
                rmse=float(np.sqrt(mean_squared_error(y, p))),
                mae=float(mean_absolute_error(y, p)))


def train_single_T_seeded(X_train_seq, y_train, X_val_seq, y_val, device, T,
                          seed, batch_size=32):
    """Identical to cross_validation.train_single_T but with a real seed."""
    set_seed(seed)
    model = BalancedE2ERegressionNet(
        input_dim=1280, pool_hidden=32, head_hidden=128, dropout=0.6,
        temperature=T, num_layers=2
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
    best_val_r2 = -float('inf')
    best_state = None
    patience = 0
    n_train = len(X_train_seq)
    indices = np.arange(n_train)

    for epoch in range(100):
        model.train()
        np.random.shuffle(indices)
        for start in range(0, n_train, batch_size):
            batch_idx = indices[start:start + batch_size]
            optimizer.zero_grad()
            for i in batch_idx:
                x = X_train_seq[i].to(device)
                y = y_train[i]
                pred, _, _ = model(x)
                loss = nn.MSELoss()(pred, torch.tensor(y, dtype=torch.float32).to(device))
                loss.backward()
            optimizer.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for x in X_val_seq:
                pred, _, _ = model(x.to(device))
                val_preds.append(pred.cpu().item())
        val_r2 = r2_score(y_val, np.array(val_preds))

        if val_r2 > best_val_r2:
            best_val_r2 = val_r2
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 25:
                break

    del model, optimizer
    torch.cuda.empty_cache()
    gc.collect()
    return best_state, float(best_val_r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--official_dir", default="../data/official_split")
    ap.add_argument("--seeds", default="42,123,456,789,1011",
                    help="comma-separated seeds")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    target_col = "pHopt"
    data_dir = "../data/raw"
    feat_dir = "../data/processed"
    result_dir = "../results/official_split"
    os.makedirs(result_dir, exist_ok=True)

    train_feat = f"{feat_dir}/pH_sequence_train_feat"
    test_feat = f"{feat_dir}/pH_sequence_test_feat"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} | seeds={seeds} | T={args.T}", flush=True)

    official_train_ids = set(read_fasta_ids(os.path.join(args.official_dir, "phopt_training.fasta")))
    official_val_ids = set(read_fasta_ids(os.path.join(args.official_dir, "phopt_validation.fasta")))

    train_df_full = pd.read_csv(f"{data_dir}/train_pH.csv")
    test_df = pd.read_csv(f"{data_dir}/test_pH.csv")
    train_df_full["uniprot_id"] = train_df_full["uniprot_id"].astype(str).str.strip()
    test_df["uniprot_id"] = test_df["uniprot_id"].astype(str).str.strip()

    tr_df = train_df_full[train_df_full["uniprot_id"].isin(official_train_ids)].reset_index(drop=True)
    va_df = train_df_full[train_df_full["uniprot_id"].isin(official_val_ids)].reset_index(drop=True)
    print(f"Official train={len(tr_df)}, val={len(va_df)}, test={len(test_df)}", flush=True)

    y_tr = tr_df[target_col].values
    y_va = va_df[target_col].values
    y_te = test_df[target_col].values

    print("Loading features (official train/val/test)...", flush=True)
    X_tr_seq = load_sequence_features(tr_df, train_feat)
    X_va_seq = load_sequence_features(va_df, train_feat)
    X_te_seq = load_sequence_features(test_df, test_feat)
    X_tr_mean = load_pure_mean_features(tr_df, train_feat)
    X_va_mean = load_pure_mean_features(va_df, train_feat)
    X_te_mean = load_pure_mean_features(test_df, test_feat)

    # mean-pooling KNN is seed-independent (no training) -> fit once
    scaler_m = StandardScaler()
    knn_m = KNeighborsRegressor(n_neighbors=10, weights="distance", n_jobs=1).fit(
        scaler_m.fit_transform(X_tr_mean), y_tr)
    pm_va = knn_m.predict(scaler_m.transform(X_va_mean))
    pm_te = knn_m.predict(scaler_m.transform(X_te_mean))

    rows = []
    for seed in seeds:
        print(f"\n{'='*64}\nSEED {seed} — training AWP on official train...", flush=True)
        best_state, best_val_r2 = train_single_T_seeded(
            X_tr_seq, y_tr, X_va_seq, y_va, device, args.T, seed)
        print(f"  AWP best official-val R2 (pre-KNN) = {best_val_r2:.4f}", flush=True)

        model = BalancedE2ERegressionNet(
            input_dim=1280, pool_hidden=32, head_hidden=128, dropout=0.6,
            temperature=args.T, num_layers=2
        ).to(device)
        model.load_state_dict(best_state)
        model.eval()

        X_tr_w, _ = extract_weighted_features(model, X_tr_seq, device)
        X_va_w, _ = extract_weighted_features(model, X_va_seq, device)
        X_te_w, _ = extract_weighted_features(model, X_te_seq, device)

        scaler_w = StandardScaler()
        knn_w = KNeighborsRegressor(n_neighbors=10, weights="distance", n_jobs=1).fit(
            scaler_w.fit_transform(X_tr_w), y_tr)
        pw_va = knn_w.predict(scaler_w.transform(X_va_w))
        pw_te = knn_w.predict(scaler_w.transform(X_te_w))

        w_opt = optimize_fusion_weight(pm_va, pw_va, y_va)
        pred_va = weighted_average(pm_va, pw_va, w_opt)
        pred_te = weighted_average(pm_te, pw_te, w_opt)
        m_va = metrics(y_va, pred_va)
        m_te = metrics(y_te, pred_te)

        rows.append(dict(seed=seed, split="official_val", n=len(y_va), T=args.T,
                         w=w_opt, **m_va))
        rows.append(dict(seed=seed, split="official_test", n=len(y_te), T=args.T,
                         w=w_opt, **m_te))
        print(f"  OFFICIAL VAL  (n={len(y_va)}): R2={m_va['r2']:.4f} RMSE={m_va['rmse']:.4f} MAE={m_va['mae']:.4f}", flush=True)
        print(f"  OFFICIAL TEST (n={len(y_te)}): R2={m_te['r2']:.4f} RMSE={m_te['rmse']:.4f} MAE={m_te['mae']:.4f}", flush=True)

        pd.DataFrame(rows).to_csv(
            f"{result_dir}/pH_official_split_5seed_partial.csv", index=False)
        del model, best_state, X_tr_w, X_va_w, X_te_w, knn_w, scaler_w
        torch.cuda.empty_cache()
        gc.collect()

    df = pd.DataFrame(rows)
    out_path = f"{result_dir}/pH_official_split_5seed.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}", flush=True)

    print("\n" + "=" * 70, flush=True)
    print("SUMMARY (mean ± SD over 5 seeds)", flush=True)
    for split in ["official_val", "official_test"]:
        sub = df[df["split"] == split]
        print(f"\n{split} (n={int(sub['n'].iloc[0])}):", flush=True)
        for m in ["r2", "rmse", "mae"]:
            vals = sub[m].values
            print(f"  {m.upper():5s}: {vals.mean():.4f} ± {vals.std(ddof=1):.4f}  "
                  f"[{', '.join(f'{v:.4f}' for v in vals)}]", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
