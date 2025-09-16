#!/usr/bin/env python3
import argparse
import json
import sys
import boto3
from botocore.exceptions import ClientError


def s3_get_json(bucket, key):
    s3 = boto3.client("s3")
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
        return json.loads(obj["Body"].read().decode("utf-8"))
    except ClientError as e:
        print(f"[WARN] cannot read s3://{bucket}/{key}: {e}", file=sys.stderr)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", required=True)  # WORK_PREFIX
    ap.add_argument("--versions", nargs="+", required=True)  # e.g. logreg rf lgbm
    ap.add_argument("--out", required=True)  # /opt/ml/processing/output/best.json
    args = ap.parse_args()

    best = None
    best_auc = -1.0
    best_acc = -1.0

    for v in args.versions:
        man_key = f"{args.prefix}/model/{v}/manifest.json"
        data = s3_get_json(args.bucket, man_key)
        if not data:
            continue
        auc = data.get("metrics", {}).get("valid_auc")
        acc = data.get("metrics", {}).get("accuracy", -1.0)

        # 우선순위: AUC 있으면 AUC로 비교, 없으면 accuracy
        score = None
        mode = None
        if auc is not None:
            score = float(auc)
            mode = "AUC"
            if score > best_auc:
                best_auc, best = score, {
                    "best_model_name": v,
                    "best_model_version": v,
                    "score": score,
                    "metric": "valid_auc",
                }
        else:
            score = float(acc)
            mode = "ACC"
            if auc is None and score > best_acc and best is None:
                best_acc, best = score, {
                    "best_model_name": v,
                    "best_model_version": v,
                    "score": score,
                    "metric": "accuracy",
                }

        print(f"[INFO] {v}: {mode}={score}")

    if best is None:
        raise RuntimeError("No valid manifest.json found to select best model")

    # output for PropertyFile
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(best, f, ensure_ascii=False, indent=2)
    print("[OK] best:", json.dumps(best))


if __name__ == "__main__":
    main()
