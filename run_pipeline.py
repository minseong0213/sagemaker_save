 #!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, datetime as dt, boto3
import sagemaker
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.inputs import TrainingInput

# ====== 공통 설정 ======
region = os.environ.get("AWS_REGION") or sagemaker.Session().boto_region_name
assert region == "ap-northeast-2", f"리전 확인: {region}"
role = os.environ.get("SAGEMAKER_ROLE_ARN") or sagemaker.get_execution_role()

# 학습/전처리 산출 버킷(기존)
BUCKET      = os.environ.get("BUCKET")       or "ecps-event-log"
WORK_PREFIX = os.environ.get("WORK_PREFIX")  or "ml-pipeline/churn"
RAW_PREFIX  = os.environ.get("RAW_PREFIX")   or "features"
CODE_DIR    = os.environ.get("CODE_DIR")     or "code"

# ★ Secrets Manager ARN (스크린샷 값 기본)
PG_SECRET_ARN = (
    os.environ.get("PG_SECRET_ARN")
    or "arn:aws:secretsmanager:ap-northeast-2:298966712968:secret:ecps_sagemaker_rds-pwqfdF"
)

# 배치 예측 및 리포트 산출 버킷(요구사항)
RAW_OUT_BUCKET = os.environ.get("RAW_OUT_BUCKET") or "ecps-prediction"

# 실행 ID
RUN_ID = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")

# 날짜 파티션 (기본: KST 기준 '오늘')
KST = dt.timezone(dt.timedelta(hours=9))
ref_dt_kst = dt.datetime.now(KST).date().isoformat()
RAW_OUT_PREFIX = f"predictions/dt={ref_dt_kst}"

# ====== 경로 ======
PROC_OUT      = f"s3://{BUCKET}/{WORK_PREFIX}/processing/{RUN_ID}"
MODEL_OUT     = f"s3://{BUCKET}/{WORK_PREFIX}/model/"
BEST_OUT      = f"s3://{BUCKET}/{WORK_PREFIX}/best/{RUN_ID}"
PRED_OUT      = f"s3://{RAW_OUT_BUCKET}/{RAW_OUT_PREFIX}"   # 배치 예측/후처리 결과
POSTPROC_OUT  = PRED_OUT

# 프로덕션 모델 고정(요구된 경로)
MODEL_PROD = "s3://ecps-event-log/ml-pipeline/churn/model/production/model.tar.gz"

sm_sess = sagemaker.Session()
s3 = boto3.client("s3", region_name=region)
sm = boto3.client("sagemaker", region_name=region)

REQUIRED_FILES = [
    "preprocess_split.py",
    "train_logistic.py",
    "train_random_forest.py",
    "train_lgbm.py",
    "select_best.py",
    "register_best.py",
    "postprocess_rules_and_upsert.py",
    "inference.py",
    "batch_predict.py",
]

def ensure_code_dir():
    import os
    if not os.path.isdir(CODE_DIR):
        raise FileNotFoundError(f"{CODE_DIR}/ 폴더가 없습니다.")
    missing = [f for f in REQUIRED_FILES if not os.path.isfile(os.path.join(CODE_DIR, f))]
    if missing:
        raise FileNotFoundError("다음 파일이 필요합니다:\n - " + "\n - ".join(missing))

def upload_code() -> str:
    ensure_code_dir()
    print(f"[sync] upload_data({CODE_DIR}) -> s3://{BUCKET}/{WORK_PREFIX}/code")
    return sm_sess.upload_data(path=CODE_DIR, bucket=BUCKET, key_prefix=f"{WORK_PREFIX}/code")

def s3_ls(prefix, max_keys=100):
    resp = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, MaxKeys=max_keys)
    for c in resp.get("Contents", []):
        print(c["Key"], c["Size"])

def resolve_raw_src(raw_prefix: str) -> str:
    rp = raw_prefix.strip().rstrip("/")
    return rp if rp.startswith("s3://") else f"s3://{BUCKET}/{rp}"

# 0) 코드 업로드
S3_CODE = upload_code()
S3_CODE_PY = lambda name: f"{S3_CODE.rstrip('/')}/{name}"

# 1) 전처리
RAW_SRC = resolve_raw_src(RAW_PREFIX)
print("[RAW] source:", RAW_SRC)
pre = SKLearnProcessor(
    framework_version="1.2-1",
    role=role,
    instance_type="ml.t3.medium",
    instance_count=1,
    sagemaker_session=sm_sess,
)
pre.run(
    code=S3_CODE_PY("preprocess_split.py"),
    inputs=[ProcessingInput(source=RAW_SRC, destination="/opt/ml/processing/input")],
    outputs=[
        ProcessingOutput(source="/opt/ml/processing/train", destination=f"{PROC_OUT}/train"),
        ProcessingOutput(source="/opt/ml/processing/val",   destination=f"{PROC_OUT}/val"),
        ProcessingOutput(source="/opt/ml/processing/test",  destination=f"{PROC_OUT}/test"),
    ],
    arguments=["--val-ratio","0.2","--test-ratio","0.2","--sample-frac","1.0"],
    wait=True, logs=True
)
PROC_TR, PROC_VA, PROC_TE = f"{PROC_OUT}/train", f"{PROC_OUT}/val", f"{PROC_OUT}/test"
print("[OK] split:", PROC_TR, PROC_VA, PROC_TE)

# 2) (옵션) 학습 3종 — 운영 모델을 쓸 거라면 스킵 가능
train_input = TrainingInput(PROC_TR, content_type="text/csv")
val_input   = TrainingInput(PROC_VA, content_type="text/csv")
COMMON_HP   = {"bucket": BUCKET, "work_prefix": WORK_PREFIX, "target": "label"}

def train(entry, version, extra_hp=None, instance_type="ml.m5.large"):
    est = SKLearn(
        entry_point=entry,
        source_dir=CODE_DIR,
        framework_version="1.2-1",
        py_version="py3",
        role=role,
        instance_type=instance_type,
        instance_count=1,
        sagemaker_session=sm_sess,
        output_path=f"{MODEL_OUT}{version}/",
    )
    hp = {**COMMON_HP, "version": version}
    if extra_hp: hp.update(extra_hp)
    est.set_hyperparameters(**hp)
    est.fit({"train": train_input, "validation": val_input}, wait=True, logs=True)
    desc = sm.describe_training_job(TrainingJobName=est.latest_training_job.name)
    print(f"[{version}] model.tar.gz:", desc["ModelArtifacts"]["S3ModelArtifacts"])
    s3_ls(f"{WORK_PREFIX}/model/{version}/")
    return est

# 필요 시 주석 해제
# train("train_logistic.py", "logreg", {"max_iter": 300})
# train("train_random_forest.py", "rf", {"n_estimators": 500})
# train("train_lgbm.py", "lgbm", {"num_leaves": 96, "learning_rate": 0.03, "n_estimators": 600})

# 3) (옵션) 베스트 선택 및 4) 승격 — 지금은 production tar 사용
best_name, best_ver = "lgbm", "production"

# 5) 배치 점수화
pred = SKLearnProcessor(
    framework_version="1.2-1",
    role=role,
    instance_type="ml.t3.medium",
    instance_count=1,
    sagemaker_session=sm_sess,
)
pred.run(
    code=S3_CODE_PY("batch_predict.py"),
    inputs=[
        ProcessingInput(source=f"{PROC_TE}/inference.csv", destination="/opt/ml/processing/input"),
        ProcessingInput(source=MODEL_PROD, destination="/opt/ml/processing/model"),
    ],
    outputs=[ProcessingOutput(source="/opt/ml/processing/output", destination=PRED_OUT)],
    arguments=[
        "--input",  "/opt/ml/processing/input/inference.csv",
        "--model",  "/opt/ml/processing/model/model.tar.gz",
        "--output", "/opt/ml/processing/output/preds.csv",
        "--id-col", "user_id",
        "--target", "label",
    ],
    wait=True, logs=True
)
print("[OK] batch predictions:", PRED_OUT)

# 6) 후처리(+DB 업서트)
pp_env = {
    "AWS_REGION": region,
    "AWS_DEFAULT_REGION": region,
    "PG_SECRET_ARN": PG_SECRET_ARN,   # ← 환경변수로도 전달
}

FEATURE_VERSION = os.environ.get("FEATURE_VERSION") or "fv1"
PIPELINE_RUN_ID = RUN_ID
HORIZON_DAYS = "30"
REFERENCE_DT = ref_dt_kst  # 'YYYY-MM-DD' (KST)

pp = SKLearnProcessor(
    framework_version="1.2-1",
    role=role,
    instance_count=1,
    instance_type="ml.t3.medium",
    sagemaker_session=sm_sess,
    env=pp_env,
)

pp.run(
    code=S3_CODE_PY("postprocess_rules_and_upsert.py"),
    arguments=[
        "--pred-s3",          PRED_OUT,
        "--base-s3",          PROC_TE,
        "--out-s3",           POSTPROC_OUT,
        "--model-name",       "lgbm",
        "--model-version",    best_ver,
        "--feature-version",  FEATURE_VERSION,
        "--horizon",          HORIZON_DAYS,
        "--pipeline-run-id",  PIPELINE_RUN_ID,
        "--reference-dt",     REFERENCE_DT,
        "--pg-db",            "postgres",
    ] + (["--pg-secret-arn", PG_SECRET_ARN] if PG_SECRET_ARN else []),
    wait=True, logs=True
)

print(f"[DONE] postprocess + DB upsert → {POSTPROC_OUT}")
