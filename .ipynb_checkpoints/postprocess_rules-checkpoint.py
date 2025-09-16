
import os, argparse, subprocess, sys, re
subprocess.check_call([sys.executable,"-m","pip","install","pandas","s3fs"])
import pandas as pd, s3fs

p=argparse.ArgumentParser()
p.add_argument("--pred-s3", required=True)
p.add_argument("--base-s3", required=True)
p.add_argument("--out-s3",  required=True)
args=p.parse_args()

# base.csv (user_id, dt)
base = pd.read_csv(args.base_s3.rstrip('/') + '/base.csv')

# 배치 예측 결과 모으기
fs=s3fs.S3FileSystem(anon=False)
prefix=re.sub('^s3://','', args.pred_s3.rstrip('/'))
outs=[f"s3://{p}" for p in fs.glob(prefix + "/**") if p.endswith(".out") or p.endswith(".csv")]
if not outs:
    raise RuntimeError("No prediction outputs under " + args.pred_s3)

pred = pd.concat([pd.read_csv(fs.open(f), header=None) for f in outs], ignore_index=True)
pred.columns=["prediction_score"]

if len(pred)!=len(base):
    raise RuntimeError(f"length mismatch: pred={len(pred)} base={len(base)}")

df = base.copy()
df["prediction_score"]=pred["prediction_score"].astype(float).values

def label_rule(s):
    if s>=0.85: return "A"
    if s>=0.70: return "B"
    if s>=0.50: return "C"
    return "D"

def action_rule(lbl):
    return {"A":"재구매 촉진","B":"리마인드 쿠폰","C":"장바구니 방지","D":"리뷰 유도"}[lbl]

df["policy_label"]=df["prediction_score"].apply(label_rule)
df["recommended_action"]=df["policy_label"].apply(action_rule)

cols=[c for c in ["user_id","dt","policy_label","prediction_score","recommended_action"] if c in df.columns]
if not cols: cols=df.columns.tolist()

out=args.out_s3.rstrip("/") + "/result.csv"
df[cols].to_csv(out, index=False)
print("wrote:", out)
