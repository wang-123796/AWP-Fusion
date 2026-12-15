# AWP-Fusion: A Lightweight Adaptive Weighted Pooling Model for Protein Property Prediction

Official implementation of **AWP-Fusion** plus three baseline models (**AWP**, **OphPred**, **Seq2**) for predicting three protein properties: **pHopt**, **Tm** (melting temperature) and **Topt** (optimal temperature). AWP-Fusion combines balanced weighted pooling (AWP) with standard mean pooling through a learned fusion weight.

---

## 1. Repository structure

```text
AWP-Fusion_Submission/
├── README.md                     # this file
├── environment.yml               # conda environment
├── LICENSE
├── data/
│   ├── raw/                      # Raw CSVs: train_<task>.csv / test_<task>.csv
│   ├── processed/                # ESM embeddings (.pt); GENERATED, see section 3.3
│   ├── weights/                  # Trained task weights (pH_T1.0.pt, Tm_T0.4.pt, Topt_T0.5.pt)
│   ├── official_split/           # EpHod official FASTA (7,124 / 760 / 1,971)
│   ├── patcheT_official/         # PatchET official opt train/val/test CSVs
│   ├── extract_features_1280.py  # ESM-2 650M feature extraction (1280-D, main experiments)
│   └── extract_features_320.py   # ESM-2 8M feature extraction (320-D, control experiments)
├── feature320/                   # 320-D ESM-2 (8M) control model code
├── model_AWP/                    # Model 1: AWP (Balanced Weighted Pooling + KNN)
├── model_AWP-Fusion/             # Model 2: AWP-Fusion (proposed) + analysis scripts
│   ├── run.py                    # main fusion pipeline
│   ├── cross_validation.py       # five-fold CV (all tasks)
│   ├── validation_metrics.py     # validation-set R2/RMSE/MAE
│   ├── official_split_eval.py    # single-seed evaluation on EpHod official split
│   ├── official_split_eval_5seed.py # five-seed evaluation on EpHod official split
│   ├── check_overlap.py          # sequence overlap against PatchET data
│   ├── eval_predictions.py       # generic prediction evaluator
│   ├── make_topt_fasta.py        # convert test_Topt.csv to FASTA
│   └── patch_overlap_recompute.py# stratified evaluation under overlap-exclusion protocols
├── model_OphPred/                # Model 3: OphPred (mean pooling + KNN baseline)
├── model_Seq2/                   # Model 4: Seq2 (deep-learning baseline)
├── results/                      # Predictions, figures and evaluation outputs
│   ├── patcheT_topt_pred.csv     # PatchET predictions on our 291-sequence Topt test set
│   └── pH_official_split_5seed.csv # five-seed official-split metrics
```

The four model modules are independent. All evaluation, ablation and statistical scripts live in `model_AWP-Fusion/`.

---

## 2. Environment

```bash
conda env create -f environment.yml
conda activate clean-contact
```

Key dependencies: Python 3.10, PyTorch (>= 2.0), fair-esm, scikit-learn, scipy, pandas, numpy, matplotlib, statsmodels, seaborn, biotite, biopython.

---

## 3. Data preparation

### 3.1 Raw data
The raw CSV files are included under `data/raw/`, named `train_<task>.csv` and `test_<task>.csv` (`<task>` ∈ {`pH`, `Tm`, `Topt`}). Each row has `uniprot_id`, `sequence` and the label column (`pHopt`, `tm`, `topt`).

### 3.2 ESM-2 weight files (download separately)
Feature extraction requires the official Meta ESM checkpoints. Download them from the [ESM repository](https://github.com/facebookresearch/esm) and place them in `data/weights/`:

- **1280-D (main experiments)**: `esm2_t33_650M_UR50D.pt` and `esm2_t33_650M_UR50D-contact-regression.pt`
- **320-D (control)**: `esm2_t6_8M_UR50D.pt` and `esm2_t6_8M_UR50D-contact-regression.pt`

⚠️ Both the main weights **and** the contact-regression weights are needed for each variant; loading fails if the contact-regression file is absent.

### 3.3 Generate ESM features
The `data/processed/` directory is intentionally **empty** in this repository — ESM embeddings are generated locally (they are large, task-specific and model-dependent). From the **project root**:

```bash
python data/extract_features_1280.py data/raw/train_pH.csv   data/raw/test_pH.csv
python data/extract_features_1280.py data/raw/train_Tm.csv   data/raw/test_Tm.csv
python data/extract_features_1280.py data/raw/train_Topt.csv data/raw/test_Topt.csv
```

Features are saved as `.pt` tensors of shape `[sequence_length, 1280]` under `data/processed/`. The 320-D control uses `python data/extract_features_320.py`. Edit the input list at the bottom of the extraction script if your task/split names differ.

### 3.4 Included auxiliary data
- `data/official_split/` — the three EpHod official FASTA files (`phopt_training.fasta` 7,124; `phopt_validation.fasta` 760; `phopt_testing.fasta` 1,971). Their union equals our CSV data: `train_pH.csv` (7,884) = training + validation, `test_pH.csv` (1,971) = testing.
- `data/patcheT_official/` — PatchET's official `opt` split CSVs (`train.csv`, `val.csv`, `test.csv`), used for the sequence-overlap analysis with PatchET.
- `results/patcheT_topt_pred.csv` — PatchET's predictions on **our** 291-sequence Topt test set, used to reproduce the PatchET comparison.

---

## 4. Reproducing the main results

Run each script **from the `model_AWP-Fusion/` directory** (they resolve `../data` and `../results` relative to it).

```bash
cd model_AWP-Fusion

# AWP-Fusion main pipeline (5 random seeds: 42, 123, 456, 789, 1011)
python run.py --task pH   --best_T 1.0
python run.py --task Tm   --best_T 0.4
python run.py --task Topt --best_T 0.5
```

Predictions and figures are written to `../results/<task>/`. The trained task weights used by these runs are already in `data/weights/`; AWP-Fusion additionally relies on the trained weights from the AWP model (Model 1).

Baselines:

```bash
cd model_AWP      && python run.py --task pH --best_T 1.0   # (and Tm, Topt)
cd model_OphPred  && python run.py --task pH                # (and Tm, Topt)
cd model_Seq2     && python main.py --task pH --target_col pHopt   # (and Tm, Topt; requires GPU)
```

### 4.1 Additional analyses
These scripts are also in `model_AWP-Fusion/` and run from that directory:

```bash
cd model_AWP-Fusion
python statistical_tests.py        --task pH
python ablation_mlp_depth.py       --task pH --T 1.0 --num_layers 1
python ablation_fusion_weight.py   --task pH --best_T 1.0
python intermediate_fusion.py      --task pH --best_T 1.0
python regressor_comparison.py     --task pH --best_T 1.0
python init_sensitivity.py         --task pH --T 1.0 --init_seed 42
python runtime_benchmark.py        --task pH --best_T 1.0
```

---

## 5. Plotting figures

```bash
cd model_AWP
python plot.py --task pH   --best_T 1.0 --type all
python plot.py --task Tm   --best_T 0.4 --type weight
python plot.py --task Topt --best_T 0.5 --type weight
```

Figures are saved to `results/<task>/figures/`.

---

## 6. Extended evaluation and comparison scripts

All commands below run from `model_AWP-Fusion/`.

```bash
cd model_AWP-Fusion

# --- Validation-set metrics (three tasks) ---
python validation_metrics.py --task pH   --best_T 1.0 --seed 42
python validation_metrics.py --task Tm   --best_T 0.4 --seed 42
python validation_metrics.py --task Topt --best_T 0.5 --seed 42
# -> ../results/validation/validation_metrics.csv

# --- EpHod official split, single seed ---
python official_split_eval.py --T 1.0 --official_dir ../data/official_split
# -> ../results/official_split/pH_official_split_T1.0.csv
#    (single seed 42: official val n=760 R2=0.4503; official test n=1971 R2=0.5321)

# --- EpHod official split, five seeds ---
python official_split_eval_5seed.py --T 1.0 --seeds 42,123,456,789,1011 \
    --official_dir ../data/official_split
# -> ../results/pH_official_split_5seed.csv  (bundled)
#    official test (n=1971): R2=0.5317±0.0025, RMSE=0.7901±0.0021, MAE=0.5643±0.0016
#    NOTE: unlike official_split_eval.py, this script makes the training seed
#    controllable (cross_validation.train_single_T hard-codes set_seed(42));
#    all other steps are identical.

# --- Five-fold cross-validation (all three tasks) ---
python cross_validation.py --task pH   --T 1.0
python cross_validation.py --task Tm   --T 0.4
python cross_validation.py --task Topt --T 0.5
# -> ../results/<task>/cv_search/summary_T<T>.csv

# --- PatchET comparison pipeline ---
# (a) convert our Topt test set to FASTA for external PatchET inference
python make_topt_fasta.py ../data/raw/test_Topt.csv ../results/Topt_test.fasta
# (b) evaluate PatchET's predictions (provided in ../results/patcheT_topt_pred.csv,
#     generated by running PatchET inference externally; see the PatchET repository)
python eval_predictions.py ../data/raw/test_Topt.csv ../results/patcheT_topt_pred.csv \
    --id-col accession --label-col topt --pred-col topt \
    --output ../results/patcheT_topt_metrics.csv
# (c) check sequence overlap between our test set and PatchET's training data
python check_overlap.py --test_csv ../data/raw/test_Topt.csv \
    --patch_train ../data/patcheT_official/train.csv \
    --test_seq_col sequence --train_seq_col sequence \
    --test_id_col uniprot_id --train_id_col uniprot_id
# (d) stratified comparison under three overlap-exclusion protocols
python patch_overlap_recompute.py
# -> ../results/patch_overlap_recompute.csv
```

**Notes on the extended scripts:**

- `validation_metrics.py` reproduces the stratified 15% split (`random_state=42`) used for early stopping and tuning, and reports fused-prediction metrics **on the validation set**. It reuses the trained task weights and features, so no retraining is needed.
- `official_split_eval.py` trains on the official training set (7,124), tunes the fusion weight on the official validation set (760), and reports metrics on the official test set (1,971). It reuses `cross_validation.train_single_T` and `utils.optimize_fusion_weight` so the evaluation is faithful to the original training procedure.
- `official_split_eval_5seed.py` runs the same official-split protocol over five seeds (42, 123, 456, 789, 1011) and reports mean ± SD. Since `train_single_T` hard-codes `set_seed(42)`, this script re-implements it with a seed argument; every other step is identical. This provides the official-split result comparable to methods evaluated on the same split, giving R² = 0.5317 ± 0.0025 on the official test set.
- `check_overlap.py` performs exact full-sequence matching plus UniProt accession matching between our Topt test set and PatchET's data to quantify sequence overlap.
- `eval_predictions.py` is a generic scorer (R², RMSE, MAE, Spearman) that joins predictions to ground truth by accession.
- `patch_overlap_recompute.py` evaluates both methods on nested subsets of the 291-sequence test set: the full set (n=291), excluding sequences seen in PatchET's **training** set (n=64), excluding training **and** validation (n=47), and excluding all three splits (n=20). It uses the bundled `results/patcheT_topt_pred.csv` and `data/patcheT_official/*.csv`; all paths are resolved relative to the script.

### Evaluation protocols
Primary results use **five random seeds** on fixed splits (matching the Seq2/OphPred baselines). Five-fold cross-validation is provided as an additional **robustness check**; the two protocols agree to within ΔR² ≤ 0.012 for every task.

---

## 7. Key results

### 7.1 Main results (five seeds and five-fold CV)

| Task | AWP-Fusion R² (5 seeds, mean ± SD) | Five-fold CV R² (mean ± SD) |
|------|------------------------------------|------------------------------|
| pHopt | 0.5279 ± 0.0057 | 0.5220 ± 0.0041 |
| Topt | 0.5790 ± 0.0115 | 0.5763 ± 0.0101 |
| Tm | 0.7998 ± 0.0018 | 0.7879 ± 0.0013 |

### 7.2 Results from the extended analyses

| Result | Script | Value |
|--------|--------|-------|
| Validation R² (pH / Topt / Tm) | `validation_metrics.py` | 0.4922 / 0.5750 / 0.8184 |
| Official-split test R² (pH), single seed 42 | `official_split_eval.py` | 0.5321 (≈ random re-split 0.5279) |
| Official-split test (pH), five seeds | `official_split_eval_5seed.py` | R² 0.5317±0.0025 / RMSE 0.7901±0.0021 / MAE 0.5643±0.0016 |
| Five-fold R² (pH / Topt / Tm) | `cross_validation.py` | 0.5220±0.0041 / 0.5763±0.0101 / 0.7879±0.0013 |
| PatchET overlap with our Topt test set | `check_overlap.py` | 270/291 (92.78%) |
| AWP-Fusion vs. PatchET on non-overlapping sequences | `eval_predictions.py` | R² 0.6680 vs. 0.3121 (n=64) |

Full comparisons with baselines and the PatchET/Venus-DREAM analyses are reported in the accompanying paper.

---

## 8. Citation

If you use this code, please cite:

> Wang, W., Shen, L., Wang, F., & Chang, S. (2026). AWP-Fusion: a lightweight adaptive weighted pooling model for enzyme property prediction. Manuscript submitted for publication.

Original Seq2Topt model citation:

> Qiu, S., Hu, B., Zhao, J., Xu, W., Yang, A. (2025). Seq2Topt: A Sequence-Based Deep Learning Predictor of Enzyme Optimal Temperature. *Briefings in Bioinformatics*, 26(2). https://doi.org/10.1093/bib/bbaf114
