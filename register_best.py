#!/usr/bin/env python3
import os
import json
import boto3
import sys
from botocore.exceptions import ClientError


def main():
    # env from Pipeline (JsonGet)
    model_name = os.environ.get("MODEL_NAME")  # e.g., "lgbm"
    model_version = os.environ.get("MODEL_VERSION")  # e.g., "lgbm"
    bucket = os.environ.get("BUCKET") or os.environ.get("S3_BUCKET")
    work_prefix = os.environ.get("WORK_PREFIX")

    if not (model_version and bucket and work_prefix):
        # As a convenience, allow passing via arguments as fallback
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("--bucket", required=not bucket)
        ap.add_argument("--work_prefix", required=not work_prefix)
        ap.add_argument("--model_version", required=not model_version)
        ap.add_argument("--model_name", default=model_name or "")
        args = ap.parse_args()
        bucket = bucket or args.bucket
        work_prefix = work_prefix or args.work_prefix
        model_version = model_version or args.model_version
        model_name = model_name or args.model_name or model_version

    s3 = boto3.client("s3")
    src_key = f"{work_prefix}/model/{model_version}/model.tar.gz"
    dst_key = f"{work_prefix}/model/production/model.tar.gz"
    pointer_key = f"{work_prefix}/model/production/best.json"

    # copy model tarball
    try:
        s3.copy_object(
            Bucket=bucket, CopySource={"Bucket": bucket, "Key": src_key}, Key=dst_key
        )
    except ClientError as e:
        print(
            f"[ERROR] copy model failed: s3://{bucket}/{src_key} -> {dst_key} : {e}",
            file=sys.stderr,
        )
        raise

    # copy manifest or write pointer
    try:
        man_src = f"{work_prefix}/model/{model_version}/manifest.json"
        s3.copy_object(
            Bucket=bucket,
            CopySource={"Bucket": bucket, "Key": man_src},
            Key=pointer_key,
        )
    except ClientError:
        pointer = {
            "best_model_name": model_name,
            "best_model_version": model_version,
            "artifact_s3_uri": f"s3://{bucket}/{dst_key}",
        }
        s3.put_object(
            Bucket=bucket,
            Key=pointer_key,
            Body=json.dumps(pointer, ensure_ascii=False, indent=2).encode("utf-8"),
            ContentType="application/json",
        )

    print(f"[OK] promoted {model_version} -> s3://{bucket}/{dst_key}")


if __name__ == "__main__":
    main()
