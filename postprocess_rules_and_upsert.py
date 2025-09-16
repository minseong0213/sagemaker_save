#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SageMaker Processing에서 실행:
1) preds.csv와 base.csv를 병합(행수 일치 검증, 필요 시 row_id 정렬)
2) 스코어로衍生 컬럼 생성:
   - risk_band(VH/H/M/L), score_percentile(0~100), churn_threshold_dt(reference_dt - horizon)
3) S3에 result.csv 저장 (예: s3://ecps-prediction/predictions/dt=YYYY-MM-DD/)
4) PostgreSQL analytics.prediction_user_churn 에 SCD2 방식으로 적재:
   - 현재행(valid_until='infinity') 종료
   - 신규 스냅샷 INSERT(valid_from=NOW, valid_until='infinity')

필수/권장 인자
  --pred-s3         예측 산출 S3 prefix (preds.csv가 들어있는 경로)
  --base-s3         test/ 폴더 S3 prefix (base.csv 포함; user_id 필수, dt는 선택)
  --out-s3          result.csv 저장할 S3 prefix
  --model-version   모델 버전(테이블 칼럼/PK 용)
  --feature-version 피처 버전(테이블 칼럼)
  --horizon         예: 30
  --reference-dt    YYYY-MM-DD (KST 권장). 주어지면 base.csv에 dt 없어도 동작.
  --pg-secret-arn   (권장) Secrets Manager ARN 또는 이름 (host/port/dbname/username/password)

환경변수(선택)
  PG_SECRET_ARN         --pg-secret-arn 과 동일한 역할
  AWS_REGION / AWS_DEFAULT_REGION  boto3 리전(미지정 시 ap-northeast-2로 기본값)
"""

import os
import re
import sys
import json
import argparse
import subprocess
import io
import math
import datetime as dt

# ---------------- bootstrap: 의존성(버전 고정으로 botocore 충돌 회피) ----------------
def _pip(*args):
    print("[bootstrap] pip", " ".join(args), flush=True)
    subprocess.check_call([sys.executable, "-m", "pip"] + list(args))


def bootstrap():
    _pip("install", "-U", "pip", "setuptools", "wheel")
    # pandas는 컨테이너 내 기본 버전 사용. s3fs/fsspec, psycopg2는 호환 버전으로 고정
    _pip("install", "fsspec==2023.6.0", "s3fs==2023.6.0", "psycopg2-binary==2.9.9")


bootstrap()

import pandas as pd
import numpy as np
import boto3
import psycopg2
from psycopg2.extras import execute_values
from botocore.exceptions import ClientError


# ---------------- 유틸: 리전 ----------------
def _aws_region(secret_arn: str = "") -> str:
    """
    우선순위:
      1) 환경변수 AWS_REGION / AWS_DEFAULT_REGION
      2) Secret ARN 에 포함된 리전 (arn:aws:secretsmanager:<region>:...)
      3) 기본값 'ap-northeast-2'
    """
    env_region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if env_region:
        return env_region
    if secret_arn and secret_arn.startswith("arn:"):
        parts = secret_arn.split(":")
        if len(parts) > 4 and parts[3]:
            return parts[3]
    return "ap-northeast-2"


# ---------------- 규칙 ----------------
def label_rule(s: float) -> str:
    if pd.isna(s):
        return "L"
    if s >= 0.85:
        return "VH"
    if s >= 0.70:
        return "H"
    if s >= 0.50:
        return "M"
    return "L"


# ---------------- Secrets / PG 환경 ----------------
def load_pg_secrets_from_arn(secret_arn: str) -> dict:
    """
    Secrets Manager 비밀에서 PG 접속 정보 로드.
    - region 명시
    - dbname 없을 때 dbInstanceIdentifier(예: ecps1) 사용
    - 최후 fallback은 'postgres'
    """
    if not secret_arn:
        return {}
    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "ap-northeast-2"
    sm = boto3.client("secretsmanager", region_name=region)
    try:
        sec = sm.get_secret_value(SecretId=secret_arn)
        payload = sec.get("SecretString") or sec.get("SecretBinary")
        data = json.loads(payload) if isinstance(payload, str) else {}

        host = data.get("host") or data.get("PG_HOST")
        port = str(data.get("port") or data.get("PG_PORT") or "5432")

        # dbname 우선, 없으면 database → dbInstanceIdentifier(예: ecps1) → postgres
        db = (
            data.get("dbname")
            or data.get("database")
            or data.get("PG_DB")
            or data.get("dbInstanceIdentifier")
            or "postgres"
        )

        user = data.get("username") or data.get("PG_USER") or data.get("user")
        pw   = data.get("password") or data.get("PG_PASSWORD")

        return {
            "PG_HOST": host,
            "PG_PORT": port,
            "PG_DB": db,
            "PG_USER": user,
            "PG_PASSWORD": pw,
        }
    except ClientError as e:
        print(f"[warn] secrets load failed: {e}", file=sys.stderr)
        return {}




def resolve_pg_params(args):
    secret_arn = getattr(args, "pg_secret_arn", "") or os.getenv("PG_SECRET_ARN") or ""
    creds = load_pg_secrets_from_arn(secret_arn) if secret_arn else {}

    host = os.getenv("PG_HOST") or creds.get("PG_HOST") or args.pg_host
    port = int(os.getenv("PG_PORT") or creds.get("PG_PORT") or (args.pg_port or 5432))
    # DB 이름: ENV > Secret(dbname/database/dbInstanceIdentifier) > CLI > 'postgres'
    db   = os.getenv("PG_DB") or creds.get("PG_DB") or args.pg_db or "postgres"
    user = os.getenv("PG_USER") or creds.get("PG_USER") or args.pg_user
    pw   = os.getenv("PG_PASSWORD") or creds.get("PG_PASSWORD") or args.pg_password

    if not all([host, port, db, user, pw]):
        print(f"[debug] secret_arn set? {bool(secret_arn)} host={host} port={port} db={db} user={user}", flush=True)
        raise RuntimeError(
            "PG connection info incomplete. Provide env PG_* or --pg-*, "
            "or --pg-secret-arn / PG_SECRET_ARN"
        )
    return host, port, db, user, pw

# ---------------- IO ----------------
def read_base(base_s3: str, reference_dt: str) -> pd.DataFrame:
    base_uri = base_s3.rstrip("/") + "/base.csv"
    print("[read] base:", base_uri, flush=True)
    df = pd.read_csv(base_uri)

    if "user_id" not in df.columns:
        raise RuntimeError("base.csv에 user_id 컬럼이 필요합니다.")

    ref_dt_str = (reference_dt or "").strip()
    if ref_dt_str:
        ref_date = pd.to_datetime(ref_dt_str).date()
        df["reference_dt_base"] = ref_date  # 추후 병합/검증용
    else:
        if "dt" not in df.columns:
            raise RuntimeError("base.csv에 dt 컬럼이 없고 --reference-dt 도 주어지지 않았습니다.")
        # dt는 date로만 사용
        df["reference_dt_base"] = pd.to_datetime(df["dt"]).dt.date

    return df


def _pick_score_column(pred_df: pd.DataFrame) -> pd.Series:
    cols = [c.lower() for c in pred_df.columns]
    colmap = dict(zip(cols, pred_df.columns))

    # 우선순위: score > prediction_score > proba_1 > proba1 > 단일 컬럼 > 첫 실수형 컬럼
    if "score" in colmap:
        s = pd.to_numeric(pred_df[colmap["score"]], errors="coerce")
        return s
    if "prediction_score" in colmap:
        s = pd.to_numeric(pred_df[colmap["prediction_score"]], errors="coerce")
        return s

    for key in ["proba_1", "proba1", "prob_1", "prob1"]:
        if key in colmap:
            s = pd.to_numeric(pred_df[colmap[key]], errors="coerce")
            return s

    if pred_df.shape[1] == 1:
        s = pd.to_numeric(pred_df.iloc[:, 0], errors="coerce")
        return s

    for c in pred_df.columns:
        ser = pd.to_numeric(pred_df[c], errors="coerce")
        if ser.notna().any():
            return ser

    raise RuntimeError("preds.csv에서 스코어 컬럼을 찾지 못했습니다.")


def read_predictions(pred_s3: str) -> pd.DataFrame:
    import s3fs
    fs = s3fs.S3FileSystem(anon=False)
    prefix = re.sub("^s3://", "", pred_s3.rstrip("/"))
    objs = fs.glob(prefix + "/**")
    cands = [f"s3://{p}" for p in objs if p.endswith(".csv") or p.endswith(".out")]
    if not cands:
        raise RuntimeError("No prediction outputs under " + pred_s3)

    sel = next((p for p in cands if p.endswith("preds.csv")), None) or cands[0]
    print("[read] pred:", sel, flush=True)

    try:
        pred_raw = pd.read_csv(sel)
    except Exception:
        pred_raw = pd.read_csv(sel, header=None)

    if "row_id" in pred_raw.columns:
        pred_raw = pred_raw.sort_values("row_id").reset_index(drop=True)

    score = _pick_score_column(pred_raw)
    out = pd.DataFrame({
        "prediction_score": pd.to_numeric(score, errors="coerce").astype(float)
    })
    return out


def write_result_to_s3(df: pd.DataFrame, out_s3: str):
    if not out_s3:
        return
    out_uri = out_s3.rstrip("/") + "/result.csv"
    print("[write] result ->", out_uri, flush=True)
    df.to_csv(out_uri, index=False)


# ---------------- DB ----------------
TABLE = "analytics.prediction_user_churn"

TMP_DDL = f"""
CREATE TEMP TABLE tmp_pred (
  user_id                 BIGINT,
  model_version           TEXT,
  feature_version         TEXT,
  reference_dt            TIMESTAMPTZ,
  churn_horizon_days      INT,
  churn_threshold_dt      TIMESTAMPTZ,
  churn_probability_raw   DOUBLE PRECISION,
  risk_band               TEXT,
  score_percentile        DOUBLE PRECISION,
  top1_feature            TEXT,
  top1_shap               DOUBLE PRECISION,
  top2_feature            TEXT,
  top2_shap               DOUBLE PRECISION,
  top3_feature            TEXT,
  top3_shap               DOUBLE PRECISION,
  order_count             INT,
  total_spend             BIGINT,
  avg_order_value         DOUBLE PRECISION,
  avg_days_between_orders DOUBLE PRECISION,
  login_count             INT,
  cart_count              INT,
  recency_days            INT,
  rfm_sum                 INT,
  age                     INT,
  gender                  TEXT,
  age_group               TEXT,
  used_coupon             BOOLEAN,
  avg_cart_per_login      DOUBLE PRECISION,
  category_diversity      DOUBLE PRECISION,
  rfm_bucket              TEXT,
  kmeans_cluster          TEXT,
  action_code_suggested   TEXT,
  imputations_count       INT,
  anomalies_count         INT,
  pipeline_run_id         TEXT,
  data_cutoff_at          TIMESTAMPTZ
);
"""

CLOSE_CURRENT_SQL = f"""
UPDATE {TABLE} t
SET valid_until = NOW()
FROM tmp_pred s
WHERE t.user_id = s.user_id
  AND t.model_version = s.model_version
  AND t.churn_horizon_days = s.churn_horizon_days
  AND t.valid_until = 'infinity'::timestamptz;
"""

INSERT_NEW_SQL = f"""
INSERT INTO {TABLE}(
  user_id, scored_at, model_name, model_version, feature_version, data_cutoff_at,
  reference_dt, churn_horizon_days, churn_threshold_dt, churn_probability_raw,
  risk_band, score_percentile, top1_feature, top1_shap, top2_feature, top2_shap,
  top3_feature, top3_shap, order_count, total_spend, avg_order_value, avg_days_between_orders,
  login_count, cart_count, recency_days, rfm_sum, age, gender, age_group, used_coupon,
  avg_cart_per_login, category_diversity, rfm_bucket, kmeans_cluster, action_code_suggested,
  imputations_count, anomalies_count, pipeline_run_id, valid_from, valid_until
)
SELECT
  user_id, NOW(), 'lgbm', model_version, feature_version, data_cutoff_at,
  reference_dt, churn_horizon_days, churn_threshold_dt, churn_probability_raw,
  risk_band, score_percentile, top1_feature, top1_shap, top2_feature, top2_shap,
  top3_feature, top3_shap, order_count, total_spend, avg_order_value, avg_days_between_orders,
  login_count, cart_count, recency_days, rfm_sum, age, gender, age_group, used_coupon,
  avg_cart_per_login, category_diversity, rfm_bucket, kmeans_cluster, action_code_suggested,
  COALESCE(imputations_count, 0), COALESCE(anomalies_count, 0), pipeline_run_id, NOW(), 'infinity'
FROM tmp_pred;
"""


# ---------------- MAIN ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-s3", required=True, help="예측 산출 S3 prefix (preds.csv 포함)")
    ap.add_argument("--base-s3", required=True, help="test/ 폴더( base.csv 포함 )")
    ap.add_argument("--out-s3", default="", help="result.csv 저장 S3 prefix (예: s3://ecps-prediction/predictions/dt=YYYY-MM-DD/)")

    ap.add_argument("--model-name", default="lgbm")  # 테이블 제약상 'lgbm' 사용
    ap.add_argument("--model-version", required=True)
    ap.add_argument("--feature-version", required=True)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--reference-dt", required=True, help="YYYY-MM-DD (KST 권장)")
    ap.add_argument("--data-cutoff-at", default="", help="기준 데이터 시점 (미지정 시 reference_dt 사용)")
    ap.add_argument("--pipeline-run-id", default="")

    # PG 연결 (Secrets 또는 직접)
    ap.add_argument("--pg-secret-arn", default="")
    ap.add_argument("--pg-host", default="")
    ap.add_argument("--pg-port", type=int, default=5432)
    ap.add_argument("--pg-db", default="")
    ap.add_argument("--pg-user", default="")
    ap.add_argument("--pg-password", default="")
    args = ap.parse_args()

    # 1) 로드
    base = read_base(args.base_s3, args.reference_dt)   # user_id (+ dt 선택)
    pred = read_predictions(args.pred_s3)               # prediction_score

    # 길이 검증
    if len(base) != len(pred):
        raise RuntimeError(f"length mismatch: base={len(base)} pred={len(pred)}")

    # 2) 병합 및衍生
    df = base.copy().reset_index(drop=True)
    df["churn_probability_raw"] = pd.to_numeric(pred.iloc[:, 0], errors="coerce").astype(float).values

    df["risk_band"] = df["churn_probability_raw"].apply(label_rule)
    df["score_percentile"] = (df["churn_probability_raw"].rank(pct=True, method="average") * 100.0).astype(float)

    # reference_dt / data_cutoff_at / threshold (타임존 일관성: naive → UTC로 가정)
    ref_dt = pd.to_datetime(args.reference_dt)
    data_cutoff = pd.to_datetime(args.data_cutoff_at) if args.data_cutoff_at else ref_dt
    df["reference_dt"] = ref_dt.tz_localize("UTC") if ref_dt.tzinfo is None else ref_dt
    df["data_cutoff_at"] = data_cutoff.tz_localize("UTC") if data_cutoff.tzinfo is None else data_cutoff
    df["churn_horizon_days"] = int(args.horizon)
    df["churn_threshold_dt"] = df["reference_dt"] - pd.to_timedelta(df["churn_horizon_days"], unit="D")

    # 선택 컬럼 매핑 (base.csv에 있으면 사용)
    opt_cols = {
        "order_count": "order_count",
        "total_spend": "total_spend",
        "avg_order_value": "avg_order_value",
        "avg_days_between_orders": "avg_days_between_orders",
        "login_count": "login_count",
        "cart_count": "cart_count",
        "recency_days": "recency_days",
        "rfm_sum": "rfm_sum",
        "age": "age",
        "gender": "gender",
        "age_group": "age_group",
        "used_coupon": "used_coupon",
        "category_diversity": "category_diversity",
        "rfm_bucket": "rfm_bucket",
        "kmeans_cluster": "kmeans_cluster",
    }
    for src, dst in opt_cols.items():
        if src in df.columns:
            df[dst] = df[src]
        else:
            df[dst] = None

    # 파생: avg_cart_per_login
    if "cart_count" in df.columns and "login_count" in df.columns:
        denom = pd.to_numeric(df["login_count"], errors="coerce").replace(0, np.nan)
        df["avg_cart_per_login"] = pd.to_numeric(df["cart_count"], errors="coerce") / denom
        df["avg_cart_per_login"] = df["avg_cart_per_login"].fillna(0.0)
    else:
        df["avg_cart_per_login"] = None

    # 액션 코드(추천)
    action_map = {"VH": "재구매 촉진", "H": "리마인드 쿠폰", "M": "장바구니 방지", "L": "리뷰 유도"}
    df["action_code_suggested"] = df["risk_band"].map(action_map)

    # 메타
    df["model_version"] = args.model_version
    df["feature_version"] = args.feature_version
    df["pipeline_run_id"] = args.pipeline_run_id or ""
    df["imputations_count"] = 0
    df["anomalies_count"] = 0

    # 3) S3 output (result.csv)
    if args.out_s3:
        keep = [c for c in ["user_id", "dt", "churn_probability_raw", "risk_band", "score_percentile", "action_code_suggested"] if c in df.columns]
        out_df = df[keep].copy() if keep else df.copy()
        write_result_to_s3(out_df, args.out_s3)

    # 4) DB SCD2 업서트
    host, port, db, user, pw = resolve_pg_params(args)
    print(f"[pg] host={host} port={port} db={db} user={user}", flush=True)

    ins_cols = [
        "user_id", "model_version", "feature_version", "reference_dt", "churn_horizon_days",
        "churn_threshold_dt", "churn_probability_raw", "risk_band", "score_percentile",
        "top1_feature", "top1_shap", "top2_feature", "top2_shap", "top3_feature", "top3_shap",
        "order_count", "total_spend", "avg_order_value", "avg_days_between_orders",
        "login_count", "cart_count", "recency_days", "rfm_sum", "age", "gender", "age_group", "used_coupon",
        "avg_cart_per_login", "category_diversity", "rfm_bucket", "kmeans_cluster", "action_code_suggested",
        "imputations_count", "anomalies_count", "pipeline_run_id", "data_cutoff_at",
    ]
    for c in ins_cols:
        if c not in df.columns:
            df[c] = None
    payload = df[ins_cols].values.tolist()

    conn = psycopg2.connect(
        host=host, port=port, dbname=db, user=user, password=pw,
        connect_timeout=5, options='-c statement_timeout=120000'
    )
    try:
        with conn.cursor() as cur:
            cur.execute(TMP_DDL)
            execute_values(
                cur,
                "INSERT INTO tmp_pred (" + ",".join(ins_cols) + ") VALUES %s",
                payload,
                page_size=1000
            )
            cur.execute(CLOSE_CURRENT_SQL)
            cur.execute(INSERT_NEW_SQL)
        conn.commit()
        print("[OK] upserted into analytics.prediction_user_churn", flush=True)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
