"""Check sequence overlap between our Topt test set and PatchET's training data.

Two checks:
  1. Exact match of full sequences (after uppercasing/stripping).
  2. UniProt accession overlap.

Usage:
  python check_overlap.py --test <our_test.csv> --patch-train <PatchET/data/opt/train.csv> --seq-col sequence --label-col topt
"""
import argparse
import pandas as pd


def norm(seq):
    return "".join(str(seq).split()).upper()


def main(args):
    test = pd.read_csv(args.test_csv)
    train = pd.read_csv(args.patch_train)

    test_col = args.test_seq_col
    train_col = args.train_seq_col
    print(f"Our test: {len(test)} rows, seq col '{test_col}'")
    print(f"PatchET train: {len(train)} rows, seq col '{train_col}', columns={list(train.columns)[:6]}")

    test_seqs = set(norm(s) for s in test[test_col].dropna())
    train_seqs = set(norm(s) for s in train[train_col].dropna())
    overlap = test_seqs & train_seqs
    print(f"\n[Exact full-sequence overlap]")
    print(f"  Our unique test seqs: {len(test_seqs)}")
    print(f"  PatchET train seqs:   {len(train_seqs)}")
    print(f"  Overlapping:          {len(overlap)} ({100*len(overlap)/len(test_seqs):.2f}% of test)")

    # accession overlap if possible
    if args.test_id_col in test.columns and args.train_id_col in train.columns:
        t_ids = set(str(x).strip() for x in test[args.test_id_col].dropna())
        p_ids = set(str(x).strip() for x in train[args.train_id_col].dropna())
        id_ov = t_ids & p_ids
        print(f"\n[Accession overlap]")
        print(f"  Overlapping accessions: {len(id_ov)} ({100*len(id_ov)/len(t_ids):.2f}% of test)")
        if id_ov:
            print(f"  Examples: {list(id_ov)[:10]}")

    # report which test IDs overlap by sequence
    if overlap:
        rows = []
        for _, r in test.iterrows():
            if norm(r[test_col]) in overlap:
                rows.append(r.get(args.test_id_col, "NA"))
        print(f"  Overlapping test IDs (first 20): {rows[:20]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--patch_train", required=True)
    ap.add_argument("--test_seq_col", default="sequence")
    ap.add_argument("--train_seq_col", default="sequence")
    ap.add_argument("--test_id_col", default="uniprot_id")
    ap.add_argument("--train_id_col", default="uniprot_id")
    main(ap.parse_args())
