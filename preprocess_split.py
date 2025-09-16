import glob
import argparse
import subprocess
import sys
import numpy as np

subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas", "pyarrow"])
import pandas as pd
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--val-ratio", type=float, default=0.2)
p.add_argument("--test-ratio", type=float, default=0.2)
p.add_argument("--sample-frac", type=float, default=1.0)
args = p.parse_args()

IN = Path("/opt/ml/processing/input")
OUT_TR = Path("/opt/ml/processing/train")
OUT_TR.mkdir(parents=True, exist_ok=True)
OUT_VA = Path("/opt/ml/processing/val")
OUT_VA.mkdir(parents=True, exist_ok=True)
OUT_TE = Path("/opt/ml/processing/test")
OUT_TE.mkdir(parents=True, exist_ok=True)

# 1) parquet 로드
files = glob.glob(str(IN / "**/*.parquet"), recursive=True)
if not files:
    raise RuntimeError("No parquet files found under input")
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

# 2) 스키마 정리
label_col = "churn"
id_cols = ["user_id", "dt"]
all_numeric = [
    "age",
    "tenure_days",
    "num_interests",
    "recency_score",
    "frequency_score",
    "monetary_score",
    "monetary_avg_order",
    "avg_items_per_order",
    "frequency_last_30d",
    "frequency_last_90d",
    "days_between_orders",
    "coupon_usage_rate",
    "days_since_last_session",
    "cart_additions_last_30d",
]
if "gender" in df.columns:
    df["gender_encoded"] = (df["gender"].astype(str).str.upper().str[0] == "F").astype(
        np.int8
    )
else:
    df["gender_encoded"] = 0
num_features = all_numeric + ["gender_encoded"]

# 누락/결측 처리
for c in num_features:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    else:
        df[c] = 0.0

# 3) (옵션) 샘플링
df = df.sample(frac=min(max(args.sample_frac, 0.0), 1.0), random_state=42).reset_index(
    drop=True
)

# 4) 셔플 & split
df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
n = len(df)
n_te = int(n * args.test_ratio)
n_va = int(n * args.val_ratio)
te = df.iloc[:n_te].copy()
va = df.iloc[n_te : n_te + n_va].copy()
tr = df.iloc[n_te + n_va :].copy()


def to_train_csv(frame: pd.DataFrame, path: Path):
    mat = pd.concat(
        [
            frame[[label_col]].rename(columns={label_col: "label"}),  # ← churn -> label
            frame[num_features].astype(float),
        ],
        axis=1,
    )
    mat.to_csv(path, index=False, header=True)


# 5) 저장
to_train_csv(tr, OUT_TR / "train.csv")
to_train_csv(va, OUT_VA / "val.csv")
to_train_csv(te, OUT_TE / "test.csv")  # 평가지표 계산용
te[num_features].astype(float).to_csv(
    OUT_TE / "inference.csv", index=False, header=True
)
keep_ids = [c for c in id_cols if c in te.columns]
pd.DataFrame(te[keep_ids]).to_csv(OUT_TE / "base.csv", index=False)

print(f"split -> train:{len(tr)} val:{len(va)} test:{len(te)}")
print(
    "Outputs: train/val/test.csv (label+features, no header), inference.csv (features only), base.csv (ids)"
)
