# Stolen Model Detection — Pipeline README

## Overview

This pipeline detects whether a set of suspect neural networks (ResNet-18, CIFAR-100) are stolen copies of a victim model. It produces a CSV of confidence scores (`id`, `score`) for submission.

**Pipeline stages:**

| Step | Script | Method | Output |
|------|--------|--------|--------|
| 1 | `similarity_check.py` | Output-space similarity (top-1 agreement, KL, cosine) | `results/step1_scores.csv` |
| 1b | `similarity_check_format.py` | Format step 1 output into submission CSV | `results/step1_scores_formatted.csv` |
| 2 | `step2b_dataset_inference_aug.py` | GMM density gap with victim's augmentations | `results/step2b_scores.csv` |
| 3 | `step3_modelDiff.py` | ModelDiff — decision boundary geometry (DDV) | `results/step3_scores.csv` |
| 4 | `step4_CKA_neuronalign.py` | CKA + neuron alignment across layers | `results/step4_scores.csv` |
| Final | `merge_csv.py` | Weighted ensemble of all steps | `results/submission_final_1.csv` |

---

## Prerequisites

Create the results directory before running:

```bash
mkdir -p results
```

---

## Input Files

| Placeholder | Description |
|-------------|-------------|
| `/path/to/victim/weights.safetensors` | Victim model weights (`.safetensors` format) |
| `/path/to/suspect_models/` | Directory containing all 360 suspect model `.safetensors` files |
| `/path/to/train_main_idx.json` | JSON file listing the victim's training sample indices into CIFAR-100 |

CIFAR-100 will be auto-downloaded to `./data/` on first run.

---

## Step-by-Step Commands

### Step 1 — Prediction Agreement & Soft Label Similarity

Runs the victim and each suspect model over the victim's training data. Computes top-1 agreement, KL divergence, and cosine similarity between their outputs.

```bash
python similarity_check.py \
  --victim_path   /path/to/victim/weights.safetensors \
  --suspect_dir   /path/to/suspect_models/ \
  --indices_path  /path/to/train_main_idx.json \
  --output_csv    results/step1_scores.csv \
  --batch_size    1024 \
  --num_workers   16
```

### Step 1b — Format Step 1 Output

Converts the raw step 1 CSV into a submission-ready `id, score` CSV using a weighted combination of the three metrics.

```bash
python similarity_check_format.py \
  --input_csv  results/step1_scores.csv \
  --output_csv results/step1_scores_formatted.csv
```

---

### Step 2 — Dataset Inference with Augmentation

Applies the victim's exact training augmentation pipeline to member (training) and non-member (test) images, extracts logits, fits a GMM on member features, and measures the log-likelihood gap. A large gap indicates the model has memorized the victim's training distribution.

```bash
python step2b_dataset_inference_aug.py \
  --suspect_dir   /path/to/suspect_models/ \
  --indices_path  /path/to/train_main_idx.json \
  --output_csv    results/step2b_scores.csv \
  --n_aug_passes  10 \
  --n_components  5 \
  --n_member      5000 \
  --n_nonmember   5000 \
  --batch_size    1024 \
  --num_workers   16
```

---

### Step 3 — ModelDiff (Decision Distance Vector)

For each random noise input, binary-searches for the minimum perturbation that changes the model's prediction. The resulting Decision Distance Vector (DDV) encodes boundary geometry. Stolen models have DDVs that correlate strongly (Pearson r ≈ 1) with the victim's DDV.

```bash
python step3_modelDiff.py \
  --victim_path    /path/to/victim/weights.safetensors \
  --suspect_dir    /path/to/suspect_models/ \
  --output_csv     results/step3_scores.csv \
  --n_samples      5000 \
  --batch_size     2048 \
  --n_search_steps 20 
```


---

### Step 4 — CKA + Neuron Alignment

Extracts internal representations at 5 ResNet layers (layer1–4, avgpool) for both the victim and each suspect. Computes:
- **Linear CKA** per layer — rotation/scale-invariant structural similarity (catches fine-tuned/pruned copies)
- **Neuron alignment** at the penultimate layer — fraction of victim neurons with a well-correlated partner in the suspect

Final score = `0.6 × mean_CKA + 0.4 × alignment`.

```bash
python step4_CKA_neuronalign.py \
  --victim_path   /path/to/victim/weights.safetensors \
  --suspect_dir   /path/to/suspect_models/ \
  --indices_path  /path/to/train_main_idx.json \
  --output_csv    results/step4_scores.csv \
  --n_samples     2000 \
  --batch_size    1024 \
  --num_workers   16
```

---

### Final — Merge All Scores

Combines all four step scores into a single weighted ensemble:

| Step | Weight | Method |
|------|--------|--------|
| Step 1 | 0.25 | Prediction agreement |
| Step 2 | 0.10 | Dataset inference (augmented) |
| Step 3 | 0.35 | ModelDiff DDV |
| Step 4 | 0.30 | CKA + neuron alignment |

```bash
python merge_csv.py
```

Output: `results/submission_final_1.csv` — 360 rows, columns `id` and `score`.

---

## Submission

Update `FILE_PATH` in `submission.py` to point to your final CSV, then run:

```bash
python submission.py
```

---

## Expected Output Files

```
results/
├── step1_scores.csv                  # Step 1 raw metrics
├── step1_scores_formatted.csv        # Step 1 formatted (id, score)
├── step2b_scores.csv                 # Step 2 submission scores
├── step2b_scores_debug.csv           # Step 2 with gap values
├── step3_scores.csv                  # Step 3 submission scores
├── step3_scores_debug.csv            # Step 3 with pearson_r values
├── step3_scores_victim_ddv.npy       # Victim DDV (saved for inspection)
├── step4_scores.csv                  # Step 4 submission scores
├── step4_scores_debug.csv            # Step 4 with per-layer CKA values
└── submission_final_1.csv            # Final weighted ensemble — submit this
```

