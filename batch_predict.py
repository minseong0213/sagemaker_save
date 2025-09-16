#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import tarfile
import argparse
import sys
import subprocess
import json
from typing import List, Optional
import pandas as pd


def log(msg: str):
    print(msg, flush=True)


def pip_install(pkgs: List[str]):
    if not pkgs:
        return
    cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir"] + pkgs
    log(f"[pip] installing: {' '.join(pkgs)}")
    subprocess.check_call(cmd)


def ensure_deps():
    need = []
    try:
        import lightgbm  # noqa
    except Exception:
        need.append("lightgbm==4.3.0")
    try:
        import xgboost  # noqa
    except Exception:
        need.append("xgboost>=1.7.6,<2.0.0")
    if need:
        try:
            pip_install(need)
        except Exception as e:
            log(f"[WARN] optional deps install failed: {e}")


def extract_tar_gz(tar_path: str, to_dir: str):
    os.makedirs(to_dir, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        members = []
        for m in tar.getmembers():
            dst = os.path.abspath(os.path.join(to_dir, m.name))
            if dst.startswith(os.path.abspath(to_dir)):
                members.append(m)
        tar.extractall(to_dir, members=members)


def find_model_file(root_dir: str) -> Optional[str]:
    pri = ["model.joblib", "model.pkl", "model/model.joblib", "model/model.pkl"]
    for name in pri:
        p = os.path.join(root_dir, name)
        if os.path.isfile(p):
            return p
    cand = []
    for d, _, fs in os.walk(root_dir):
        for f in fs:
            if f.lower().endswith((".joblib", ".pkl")):
                cand.append(os.path.join(d, f))
    if not cand:
        return None
    cand.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return cand[0]


def load_model(model_path: str):
    ensure_deps()
    try:
        import joblib

        return joblib.load(model_path)
    except Exception:
        import pickle

        with open(model_path, "rb") as f:
            return pickle.load(f)


def run_predict(
    input_csv: str,
    model_tar: str,
    output_csv: str,
    target: str,
    id_col: Optional[str],
    drop_cols: List[str],
):
    work = "/tmp/model_artifacts"
    extract_tar_gz(model_tar, work)
    model_file = find_model_file(work)
    if not model_file:
        raise FileNotFoundError("model file not found in tar")
    model = load_model(model_file)
    log(f"[model] {type(model)}")

    df = pd.read_csv(input_csv)
    # 결과에 id_col을 남기고 싶으면 입력에도 있어야 함(없어도 동작)
    if id_col and id_col not in df.columns:
        id_col = None

    use = df.copy()
    for c in [target, id_col]:
        if c and c in use.columns:
            use = use.drop(columns=[c])
    for c in drop_cols or []:
        if c in use.columns:
            use = use.drop(columns=[c])

    out = pd.DataFrame()
    if id_col:
        out[id_col] = df[id_col].values

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(use)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            score = proba[:, -1]  # 양성 확률(마지막)
            out["prediction"] = (score >= 0.5).astype(int)
            out["prediction_score"] = score
        else:
            out["prediction_score"] = proba.ravel()
    else:
        pred = model.predict(use)
        out["prediction"] = pred
        if pred.ndim == 1:
            pred = pred.reshape(-1, 1)
        if pred.shape[1] == 1:
            out["prediction_score"] = pred[:, 0]

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    out.to_csv(output_csv, index=False)
    meta = {"rows": len(out), "cols": list(out.columns)}
    with open(os.path.join(os.path.dirname(output_csv), "predict_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log(f"[save] {output_csv} rows={len(out)}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--target", default="label")
    p.add_argument("--id-col", default=None)
    p.add_argument("--drop-cols", nargs="*", default=[])
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run_predict(a.input, a.model, a.output, a.target, a.id_col, a.drop_cols or [])
    log("[OK] batch_predict complete")
