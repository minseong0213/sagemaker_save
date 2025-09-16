#!/usr/bin/env python3
import argparse
import json
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.pipeline import Pipeline as SkPipeline

# ★ 추가: 컨테이너 내에 lightgbm 설치 (가벼운 wheel 사용)
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "install", "lightgbm==4.3.0"])

from lightgbm import LGBMClassifier

# --- helpers copy ---
import os
import glob
import tarfile
import io
import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_split(split_dir):
    paths = glob.glob(os.path.join(split_dir, "*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV in {split_dir}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    return df


def build_xy(df, target):
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    y = df[target]
    X = df.drop(columns=[target])
    num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=False), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return X, y, pre


def save_model_and_upload(model, s3_bucket, work_prefix, version):
    import joblib

    os.makedirs("/opt/ml/model", exist_ok=True)
    joblib.dump(model, "/opt/ml/model/model.joblib")
    tar_bytes = io.BytesIO()
    with tarfile.open(fileobj=tar_bytes, mode="w:gz") as tar:
        tar.add("/opt/ml/model", arcname=".")
    tar_bytes.seek(0)
    key = f"{work_prefix}/model/{version}/model.tar.gz"
    boto3.client("s3").upload_fileobj(tar_bytes, s3_bucket, key)
    return f"s3://{s3_bucket}/{key}"


def write_manifest_and_upload(bucket, work_prefix, version, metrics, artifact_uri):
    obj = {
        "model_name": version,
        "version": version,
        "metrics": metrics,
        "artifact_s3_uri": artifact_uri,
    }
    boto3.client("s3").put_object(
        Bucket=bucket,
        Key=f"{work_prefix}/model/{version}/manifest.json",
        Body=json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8"),
        ContentType="application/json",
    )


# --- end helpers ---
def safe_auc(y_true, y_prob):
    try:
        if len(np.unique(y_true)) == 2:
            return float(roc_auc_score(y_true, y_prob))
    except Exception:
        pass
    return None


def dequote(x):
    if isinstance(x, str) and len(x) >= 2:
        if (x[0] == x[-1] == '"') or (x[0] == x[-1] == "'"):
            return x[1:-1]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--work_prefix", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--target", default="label")
    ap.add_argument("--num_leaves", type=int, default=96)
    ap.add_argument("--learning_rate", type=float, default=0.03)
    ap.add_argument("--n_estimators", type=int, default=600)
    args = ap.parse_args()

    # ★ 하이퍼파라미터 클린업
    args.bucket = dequote(args.bucket)
    args.work_prefix = dequote(args.work_prefix)
    args.version = dequote(args.version)
    args.target = dequote(args.target)

    df_tr = load_split("/opt/ml/input/data/train")
    df_va = load_split("/opt/ml/input/data/validation")

    X_tr, y_tr, pre = build_xy(df_tr, args.target)
    X_va, y_va, _ = build_xy(df_va, args.target)

    clf = LGBMClassifier(
        num_leaves=args.num_leaves,
        learning_rate=args.learning_rate,
        n_estimators=args.n_estimators,
        n_jobs=-1,
        random_state=42,
    )
    pipe = SkPipeline([("prep", pre), ("clf", clf)])
    pipe.fit(X_tr, y_tr)

    y_pred = pipe.predict(X_va)
    metrics = {"accuracy": float(accuracy_score(y_va, y_pred))}
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        auc = safe_auc(y_va, pipe.predict_proba(X_va)[:, 1])
        if auc is not None:
            metrics["valid_auc"] = auc

    uri = save_model_and_upload(pipe, args.bucket, args.work_prefix, args.version)
    write_manifest_and_upload(args.bucket, args.work_prefix, args.version, metrics, uri)
    print("[OK] trained LGBM, metrics:", json.dumps(metrics))


if __name__ == "__main__":
    main()
