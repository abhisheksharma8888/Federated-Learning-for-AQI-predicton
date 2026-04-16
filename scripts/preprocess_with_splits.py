#!/usr/bin/env python3
# scripts/preprocess_with_splits.py
import os, re, argparse, json, math
from glob import glob
from pathlib import Path
import numpy as np
import pandas as pd

def normalize_cols(cols):
    new=[]
    for c in cols:
        c2 = str(c).strip().lower().replace('.', '_')
        c2 = re.sub(r'_[0-9]+$', '', c2)
        new.append(c2)
    return new

def guess_feature_candidates(df):
    cand = ['pm2_5','pm10','temperature','humidity','co','no2','ozone','so2','noise','aqi']
    return [c for c in cand if c in df.columns]

def make_sequences_from_df(df, seq_len, feature_cols, target_col):
    df2 = df.dropna(subset=[target_col])
    arr = df2[feature_cols].astype('float32').values
    targ = df2[target_col].astype('float32').values
    N = len(df2)
    Xs, Ys = [], []
    for i in range(seq_len, N):
        x = arr[i-seq_len:i]
        y = targ[i]
        if np.isfinite(x).all() and np.isfinite(y):
            Xs.append(x); Ys.append(y)
    if not Xs:
        return None, None
    return np.stack(Xs), np.stack(Ys)

def main(args):
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csvs = sorted(glob(str(data_dir / "*.csv")))
    if not csvs:
        print("No CSVs found in", data_dir); return
    manifest=[]
    for i,csv in enumerate(csvs):
        try:
            df = pd.read_csv(csv)
        except Exception as e:
            print("Failed read", csv, e); continue
        df.columns = normalize_cols(df.columns)
        # choose target: prefer provided --target, else detect aqi then pm2_5
        target = args.target
        if target is None:
            for cand in ['aqi','pm2_5','pm25','pm2','no2','so2','ozone']:
                if cand in df.columns:
                    target = cand; break
        if target not in df.columns:
            print(f"Skipping {csv}: target {target} not found in columns: {list(df.columns)}"); continue
        feat = guess_feature_candidates(df)
        if not feat:
            numeric = [c for c in df.select_dtypes(include='number').columns.tolist() if c != target]
            feat = numeric[:3]
        if len(df) < args.seq_len+1:
            print(f"Skipping {csv}: too short rows={len(df)} seq_len={args.seq_len}")
            continue
        X, Y = make_sequences_from_df(df, args.seq_len, feat, target)
        if X is None:
            print("No sequences for", csv); continue
        # time-based split: last 20% test
        total = len(X)
        test_size = max(1, int(math.ceil(0.2*total)))
        train_size = total - test_size
        if train_size < 1:
            train_size = 1; test_size = total - 1
        X_train, Y_train = X[:train_size], Y[:train_size]
        X_test, Y_test = X[train_size:train_size+test_size], Y[train_size:train_size+test_size]
        out_path = out_dir / f"client_{i}.npz"
        np.savez_compressed(out_path, X_train=X_train, Y_train=Y_train, X_test=X_test, Y_test=Y_test, feature_cols=np.array(feat, dtype=object))
        manifest.append({'input_file': os.path.basename(csv), 'out_file': os.path.basename(out_path), 'train': int(X_train.shape[0]), 'test': int(X_test.shape[0]), 'features': feat})
        print(f"Saved {out_path} train={X_train.shape[0]} test={X_test.shape[0]} features={feat}")
    with open(out_dir / "manifest.json","w") as fh: json.dump(manifest, fh, indent=2)
    print("Done. Wrote manifest for", len(manifest))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="data/clients_npz_splits")
    p.add_argument("--seq_len", type=int, default=6)
    p.add_argument("--target", default=None, help="target column name (normalized). If omitted, auto-detect prefers aqi, pm2_5, no2, so2, ozone.")
    args = p.parse_args()
    main(args)
