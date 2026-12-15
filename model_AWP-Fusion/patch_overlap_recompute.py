# -*- coding: utf-8 -*-
"""Recompute PatchET vs AWP-Fusion under three overlap-exclusion protocols.

Protocols (which PatchET splits count as "seen" -> excluded):
  (A) full test set                          n=291
  (B) exclude PatchET TRAIN only             (val/test presence NOT counted as leakage)  <- NEW request
  (C) exclude PatchET TRAIN + VAL            (previous protocol; test presence not counted)
  (D) exclude TRAIN + VAL + TEST             (over-exclusion, reference only)

"Seen" is determined by exact full-sequence match OR UniProt accession match,
identical to check_overlap.py. AWP-Fusion metric = mean of per-seed R2 (5 seeds).
PatchET = single-pass inference prediction.

Run from this directory (model_AWP-Fusion/):
  python patch_overlap_recompute.py
All paths are resolved relative to this file, so the script is portable.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Portable paths: this script lives in <project>/model_AWP-Fusion/
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
DATA = os.path.join(PROJECT_ROOT, "data")
RESULTS = os.path.join(PROJECT_ROOT, "results")
TEST = os.path.join(DATA, "raw", "test_Topt.csv")
AWP_PRED = os.path.join(RESULTS, "Topt", "predictions", "AWP-Fusion_Topt_all_seeds.csv")
PATCH_PRED = os.path.join(RESULTS, "patcheT_topt_pred.csv")
PATCH_SPLITS = os.path.join(DATA, "patcheT_official")  # train.csv / val.csv / test.csv
SEEDS = ["seed_42", "seed_123", "seed_456", "seed_789", "seed_1011"]


def norm(s):
    return "".join(str(s).split()).upper()


def load_split_ids_seq(path, seq_col="sequence", id_col="accession"):
    df = pd.read_csv(path)
    ids = set(str(x).strip() for x in df[id_col].dropna())
    seqs = set(norm(s) for s in df[seq_col].dropna())
    return ids, seqs


def main():
    test = pd.read_csv(TEST)
    test["uniprot_id"] = test["uniprot_id"].astype(str).str.strip()
    awp = pd.read_csv(AWP_PRED)
    awp["uniprot_id"] = awp["uniprot_id"].astype(str).str.strip()
    pp = pd.read_csv(PATCH_PRED)
    pp["accession"] = pp["accession"].astype(str).str.strip()

    # merge everything onto the 291-row test set
    df = test.merge(awp, on="uniprot_id", how="left").merge(
        pp[["accession", "topt"]].rename(columns={"accession": "uniprot_id", "topt": "patch_pred"}),
        on="uniprot_id", how="left")
    df = df.dropna(subset=["topt", "patch_pred"] + SEEDS).reset_index(drop=True)
    print(f"Test rows after merge: {len(df)}")

    # PatchET split id/seq sets
    tr_id, tr_seq = load_split_ids_seq(os.path.join(PATCH_SPLITS, "train.csv"))
    va_id, va_seq = load_split_ids_seq(os.path.join(PATCH_SPLITS, "val.csv"))
    te_id, te_seq = load_split_ids_seq(os.path.join(PATCH_SPLITS, "test.csv"))
    print(f"PatchET split sizes: train {len(tr_id)} ids / {len(tr_seq)} seqs, "
          f"val {len(va_id)}/{len(va_seq)}, test {len(te_id)}/{len(te_seq)}")

    def seen_mask(ids, seqs):
        return df["uniprot_id"].isin(ids) | df["sequence"].map(lambda s: norm(s) in seqs)

    m_tr = seen_mask(tr_id, tr_seq)
    m_va = seen_mask(va_id, va_seq)
    m_te = seen_mask(te_id, te_seq)
    print(f"Overlap counts (by id OR seq): train={m_tr.sum()}, val={m_va.sum()}, "
          f"test={m_te.sum()}, train|val={ (m_tr|m_va).sum() }, all={ (m_tr|m_va|m_te).sum() }")

    y = df["topt"].values.astype(float)

    def metrics_subset(mask, label):
        sub = df[mask]
        n = len(sub)
        yy = sub["topt"].values.astype(float)
        ppred = sub["patch_pred"].values.astype(float)
        awp_r2s = [r2_score(yy, sub[s].values.astype(float)) for s in SEEDS]
        awp_r2_mean, awp_r2_sd = np.mean(awp_r2s), np.std(awp_r2s, ddof=1)
        # AWP RMSE/MAE use mean_pred aggregation (as in previous tables)
        awp_mp = sub["mean_pred"].values.astype(float)
        patch_r2 = r2_score(yy, ppred)
        print(f"\n--- {label}  n={n} ---")
        print(f"  PatchET   R2={patch_r2:.4f}  RMSE={np.sqrt(mean_squared_error(yy,ppred)):.4f}  "
              f"MAE={mean_absolute_error(yy,ppred):.4f}  Spearman={spearmanr(yy,ppred).correlation:.4f}")
        print(f"  AWP-Fusion R2={awp_r2_mean:.4f} ± {awp_r2_sd:.4f} (per-seed: "
              f"{[round(v,4) for v in awp_r2s]})  RMSE(mean_pred)={np.sqrt(mean_squared_error(yy,awp_mp)):.4f}  "
              f"MAE(mean_pred)={mean_absolute_error(yy,awp_mp):.4f}")
        return dict(label=label, n=n, patch_r2=patch_r2, awp_r2=awp_r2_mean, awp_r2_sd=awp_r2_sd)

    res = []
    res.append(metrics_subset(pd.Series([True]*len(df)), "A. Full test set"))
    res.append(metrics_subset(~m_tr, "B. Exclude PatchET TRAIN only (NEW)"))
    res.append(metrics_subset(~(m_tr | m_va), "C. Exclude TRAIN + VAL (previous)"))
    res.append(metrics_subset(~(m_tr | m_va | m_te), "D. Exclude TRAIN + VAL + TEST"))

    print("\n=== SUMMARY ===")
    out = pd.DataFrame(res)
    print(out.to_string(index=False))
    out.to_csv(os.path.join(RESULTS, "patch_overlap_recompute.csv"), index=False)


if __name__ == "__main__":
    main()
