#!/usr/bin/env python3
# scripts/prepare_multi_target.py
import os, argparse
from glob import glob
from pathlib import Path
import numpy as np, pandas as pd, re, math, json

def normalize_cols(cols):
    new=[]
    for c in cols:
        c2 = str(c).strip().lower().replace('.', '_')
        c2 = re.sub(r'_[0-9]+$', '', c2)
        new.append(c2)
    return new

def make_sequences(df, seq_len, feature_cols, target):
    df2 = df.dropna(subset=[target])
    arr = df2[feature_cols].astype('float32').values
    targ = df2[target].astype('float32').values
    N = len(df2)
    Xs, Ys = [], []
    for i in range(seq_len, N):
        x = arr[i-seq_len:i]
        y = targ[i]
        if np.isfinite(x).all() and np.isfinite(y):
            Xs.append(x); Ys.append(y)
    if not Xs: return None, None
    return np.stack(Xs), np.stack(Ys)

def main(args):
    data_dir = Path(args.data_dir)
    csvs = sorted(glob(str(data_dir / "*.csv")))
    targets = args.targets.split(',')
    for target in targets:
        out_dir = Path(args.out_dir) / f"target_{target}"
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest=[]
        for i, csv in enumerate(csvs):
            try:
                df = pd.read_csv(csv)
            except:
                continue
            df.columns = normalize_cols(df.columns)
            if target not in df.columns: continue
            feature_candidates = ['pm2_5','pm10','temperature','humidity','co','no2','ozone','so2','noise','aqi']
            feat = [c for c in feature_candidates if c in df.columns and c!=target]
            if not feat:
                numeric = [c for c in df.select_dtypes(include='number').columns.tolist() if c!=target]
                feat = numeric[:3]
            if len(df) < args.seq_len+1: continue
            X, Y = make_sequences(df, args.seq_len, feat, target)
            if X is None: continue
            total = len(X)
            test_size = max(1, int(math.ceil(0.2*total)))
            train_size = total - test_size
            if train_size<1:
                train_size=1; test_size = total-1
            X_train, Y_train = X[:train_size], Y[:train_size]
            X_test, Y_test = X[train_size:], Y[train_size:]
            outp = out_dir / f"client_{i}.npz"
            np.savez_compressed(outp, X_train=X_train, Y_train=Y_train, X_test=X_test, Y_test=Y_test, feature_cols=np.array(feat, dtype=object))
            manifest.append({'csv': os.path.basename(csv), 'out': os.path.basename(outp), 'train':int(X_train.shape[0]), 'test':int(X_test.shape[0])})
        with open(out_dir / "manifest.json","w") as fh: json.dump(manifest, fh, indent=2)
        print("Prepared target", target, "clients:", len(manifest))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="data/targets")
    p.add_argument("--targets", default="pm2_5,no2,so2,ozone,aqi")
    p.add_argument("--seq_len", type=int, default=6)
    args = p.parse_args()
    main(args)
