"""Convert test_Topt.csv to FASTA for PatchET inference.
Usage: python make_topt_fasta.py <input.csv> <output.fasta>
"""
import sys
import pandas as pd


def main(csv_path, fasta_path):
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}; columns: {list(df.columns)}")
    with open(fasta_path, "w", encoding="utf-8") as fh:
        for _, row in df.iterrows():
            uid = str(row["uniprot_id"])
            seq = str(row["sequence"]).strip().upper()
            fh.write(f">{uid}\n{seq}\n")
    print(f"Wrote {len(df)} sequences to {fasta_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
