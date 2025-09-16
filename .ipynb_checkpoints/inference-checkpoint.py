# code/inference.py
import os, io, json
import pandas as pd
import joblib
import numpy as np

def model_fn(model_dir):
    # /opt/ml/model/model.joblib (train_* 스크립트들이 저장한 경로)
    path = os.path.join(model_dir, "model.joblib")
    model = joblib.load(path)
    return model

def input_fn(request_body, request_content_type):
    # Batch Transform 입력: CSV (헤더 포함)
    if request_content_type == "text/csv":
        if isinstance(request_body, (bytes, bytearray)):
            request_body = request_body.decode("utf-8")
        df = pd.read_csv(io.StringIO(request_body))
        return df
    raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_object, model):
    # model은 sklearn Pipeline(prep + clf)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_object)[:, 1]
        return proba.reshape(-1, 1)  # 한 컬럼(양성확률)
    pred = model.predict(input_object).astype(float)
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)
    return pred

def output_fn(prediction, accept):
    if accept == "text/csv":
        out = io.StringIO()
        pd.DataFrame(prediction).to_csv(out, index=False, header=False)
        return out.getvalue(), accept
    return json.dumps(prediction.tolist()), "application/json"
