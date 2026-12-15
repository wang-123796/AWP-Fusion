"""Evaluate predictions against ground truth: R2, RMSE, MAE, Spearman.
Supports joining PatchET predictions (by accession) with the original test CSV.

Usage:
  python eval_predictions.py <truth.csv> <pred.csv> --id-col <id> --label-col <label> --pred-col <pred>
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def evaluate(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "Spearman": spearmanr(y_true, y_pred).correlation,
    }


def main(args):
    truth = pd.read_csv(args.truth_csv)
    pred = pd.read_csv(args.pred_csv)

    truth[args.id_col] = truth[args.id_col].astype(str).str.strip()
    pred[args.id_col] = pred[args.id_col].astype(str).str.strip()

    merged = truth[[args.id_col, args.label_col]].merge(
        pred[[args.id_col, args.pred_col]], on=args.id_col, how="inner"
    )
    print(f"Truth rows: {len(truth)}, Pred rows: {len(pred)}, Matched: {len(merged)}")
    missing = set(truth[args.id_col]) - set(pred[args.id_col])
    if missing:
        print(f"WARNING: {len(missing)} truth IDs missing in predictions, e.g. {list(missing)[:5]}")

    y_true = merged[args.label_col].values.astype(float)
    y_pred = merged[args.pred_col].values.astype(float)
    metrics = evaluate(y_true, y_pred)
    for k, v in metrics.items():
        print(f"{k} = {v:.6f}")

    out = pd.DataFrame([metrics])
    out.to_csv(args.output, index=False)
    print(f"Saved metrics to {args.output}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("truth_csv")
    ap.add_argument("pred_csv")
    ap.add_argument("--id-col", default="uniprot_id")
    ap.add_argument("--label-col", default="topt")
    ap.add_argument("--pred-col", default="topt")
    ap.add_argument("--output", default="patchET_metrics.csv")
    main(ap.parse_args())
