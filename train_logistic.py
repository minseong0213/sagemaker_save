#!/usr/bin/env python3
import argparse
import json
import sys
import os
import traceback
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def log(msg):
    print(f"[TRAIN] {msg}", flush=True)


def load_split(split_dir):
    import glob
    import os

    paths = glob.glob(os.path.join(split_dir, "*.csv"))
    if not paths:
        raise FileNotFoundError(f"No CSV in {split_dir}")
    dfs = []
    for p in paths:
        d = pd.read_csv(p)
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


def build_xy(df, target):
    assert (
        target in df.columns
    ), f"Target column '{target}' not found. cols={df.columns[:10]}"
    y = df[target]
    X = df.drop(columns=[target])
    # 타입 강제: 숫자 아닌 건 전부 string으로 본 뒤 카테고리로 처리
    num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    other_cols = [c for c in X.columns if c not in num_cols]
    # 숫자 결측 0 채움
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
    # 카테고리 결측 "NA" 채움
    for c in other_cols:
        X[c] = X[c].astype(str).fillna("NA")

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=False), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                other_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return X, y, pre, num_cols, other_cols


def safe_auc(y_true, y_prob):
    try:
        uy = np.unique(y_true)
        if len(uy) == 2:
            return float(roc_auc_score(y_true, y_prob))
    except Exception:
        pass
    return None


def save_model_and_upload(model, s3_bucket, work_prefix, version):
    import joblib
    import boto3
    import tarfile
    from io import BytesIO

    os.makedirs("/opt/ml/model", exist_ok=True)
    joblib.dump(model, "/opt/ml/model/model.joblib")

    # CloudWatch에 /opt/ml/model 내용 찍기
    log(f"/opt/ml/model files: {os.listdir('/opt/ml/model')}")

    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add("/opt/ml/model", arcname=".")
    buf.seek(0)

    key = f"{work_prefix}/model/{version}/model.tar.gz"
    boto3.client("s3").upload_fileobj(buf, s3_bucket, key)
    uri = f"s3://{s3_bucket}/{key}"
    log(f"[UPLOAD] model -> {uri}")
    return uri


def write_manifest_and_upload(bucket, work_prefix, version, metrics, artifact_uri):
    import boto3
    import json

    body = json.dumps(
        {
            "model_name": version,
            "version": version,
            "metrics": metrics,
            "artifact_s3_uri": artifact_uri,
        },
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")
    key = f"{work_prefix}/model/{version}/manifest.json"
    boto3.client("s3").put_object(
        Bucket=bucket, Key=key, Body=body, ContentType="application/json"
    )
    log(f"[UPLOAD] manifest -> s3://{bucket}/{key}")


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
    ap.add_argument("--max_iter", type=int, default=300)
    args = ap.parse_args()

    # ★ 하이퍼파라미터 클린업
    args.bucket = dequote(args.bucket)
    args.work_prefix = dequote(args.work_prefix)
    args.version = dequote(args.version)
    args.target = dequote(args.target)

    try:
        log(f"args={args}")
        df_tr = load_split("/opt/ml/input/data/train")
        df_va = load_split("/opt/ml/input/data/validation")
        log(f"train shape={df_tr.shape}, val shape={df_va.shape}")
        log(f"train head cols={df_tr.columns.tolist()[:10]}")
        log(f"val head cols={df_va.columns.tolist()[:10]}")
        assert args.target in df_tr.columns, f"train missing target {args.target}"
        assert args.target in df_va.columns, f"val missing target {args.target}"

        X_tr, y_tr, pre, num_cols, cat_cols = build_xy(df_tr, args.target)
        X_va, y_va, _, _, _ = build_xy(df_va, args.target)
        log(f"num_cols={len(num_cols)}, cat_cols={len(cat_cols)}")

        clf = LogisticRegression(max_iter=args.max_iter)
        pipe = SkPipeline([("prep", pre), ("clf", clf)])
        pipe.fit(X_tr, y_tr)
        log("fit() done")

        y_pred = pipe.predict(X_va)
        metrics = {"accuracy": float(accuracy_score(y_va, y_pred))}
        if hasattr(pipe.named_steps["clf"], "predict_proba"):
            auc = safe_auc(y_va, pipe.predict_proba(X_va)[:, 1])
            if auc is not None:
                metrics["valid_auc"] = auc
        log(f"metrics={metrics}")

        uri = save_model_and_upload(pipe, args.bucket, args.work_prefix, args.version)
        write_manifest_and_upload(
            args.bucket, args.work_prefix, args.version, metrics, uri
        )

        print("[OK] trained logistic", json.dumps(metrics))
    except Exception as e:
        traceback.print_exc()
        # 실패 원인을 CloudWatch에서 확실히 보이도록
        print(f"[FATAL] {type(e).__name__}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
