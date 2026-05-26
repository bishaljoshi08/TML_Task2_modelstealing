import pandas as pd

s1 = pd.read_csv("results/step1_scores_formatted.csv").rename(columns={"score": "s1"})
s2 = pd.read_csv("results/step2b_scores.csv").rename(columns={"score": "s2"})
s3 = pd.read_csv("results/step3_scores.csv").rename(columns={"score": "s3"})
s4 = pd.read_csv("results/step4_scores.csv").rename(columns={"score": "s4"})

df = s1.merge(s2, on="id").merge(s3, on="id").merge(s4, on="id")

# Weighted ensemble
df["score"] = (
    0.25 * df["s1"] +   # prediction agreement
    0.10 * df["s2"] +   # dataset inference
    0.35 * df["s3"] +   # ModelDiff DDV
    0.30 * df["s4"]   # CKA + neuron alignment
)

df[["id", "score"]].sort_values("id").to_csv("results/submission_final_1.csv", index=False)