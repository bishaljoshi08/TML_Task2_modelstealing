"""
Generate submission CSV (id, score) from the debug results CSV.

Usage:
  python generate_submission.py \
    --input_csv  results/step1_scores_debug.csv \
    --output_csv results/step1_scores_formatted.csv
"""

import re
import argparse
import pandas as pd


def extract_model_id(filename: str) -> int:
    stem = filename.rsplit(".", 1)[0]          # strip extension
    numbers = re.findall(r"\d+", stem)
    if not numbers:
        raise ValueError(f"Could not extract numeric ID from: {filename}")
    return int(numbers[-1])


def minmax_normalize(series: pd.Series) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(0.5, index=series.index)
    return (series - lo) / (hi - lo)


def compute_confidence(df: pd.DataFrame) -> pd.Series:
    """
    Combine metrics into a single [0, 1] confidence score.
      top1_agreement : higher → more stolen  (weight 0.4)
      kl_divergence  : lower  → more stolen  (weight 0.4, negated before norm)
      cosine_sim     : higher → more stolen  (weight 0.2)
    """
    norm_agree = minmax_normalize(df["top1_agreement"])
    norm_kl    = minmax_normalize(-df["kl_divergence"])
    norm_cos   = minmax_normalize(df["cosine_sim"])
    return 0.4 * norm_agree + 0.4 * norm_kl + 0.2 * norm_cos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv",  required=True,  help="Path to debug results CSV")
    parser.add_argument("--output_csv", default="submission.csv", help="Output submission CSV path")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)

    # Extract numeric id from model filename
    df["id"] = df["model"].apply(extract_model_id)

    # Compute confidence score
    df["score"] = compute_confidence(df).round(6)

    # Build submission: id, score — sorted by id
    submission = df[["id", "score"]].sort_values("id").reset_index(drop=True)

    submission.to_csv(args.output_csv, index=False)
    print(f"Saved {len(submission)} rows to {args.output_csv}")
    print(submission.head(10).to_string(index=False))


if __name__ == "__main__":
    main()