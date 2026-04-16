#!/usr/bin/env python3
"""
Preprocess multiple sensor CSV files into per-client sequence datasets.

Usage (PowerShell):
    venv\Scripts\activate
    python scripts\preprocess_real_data.py --data_dir data --out_dir data/clients_npz --seq_len 24 --freq H

- seq_len: number of timesteps in the input sequence (default 24)
- freq: resampling frequency if timestamp exists. Use 'H' for hourly, 'D' for daily, etc. Use "None" or omit to skip resample.
"""

import os
import re
import argparse
import json
from glob import glob
from pathlib import Path
import numpy as np
import pandas as pd

# ---------- helpers ----------
def normalize_colnames(df):
    """Lowercase, replace '.'->'_', strip trailing _digits and trim spaces."""
    orig = list(df.columns)
    new = []
    for c in orig:
        c2 = str(c).strip().lower()
        c2 = c2.replace('.', '_')
        # remove trailing underscore + digits like _1201250028
        c2 = re.sub(r'_[0-9]+$', '', c2)
        new.append(c2)
    df.columns = new
    return dict(zip(orig, new))

def best_col_match(cols, candidates):
    # exact match first, then substring match
    cols_l = [c.lower() for c in cols]
    for cand in candidates:
        if cand in cols_l:
            return cols[cols_l.index(cand)]
    for cand in candidates:
        for i, c in enumerate(cols_l):
            if cand in c:
                return cols[i]
    return None

def guess_columns(df):
    cols = list(df.columns)
    mapping = {}
    mapping['pm2_5'] = best_col_match(cols, ['pm2_5','pm25','pm2'])
    mapping['pm10']   = best_col_match(cols, ['pm10','pm_10','pm10'])
    mapping['temp']   = best_col_match(cols, ['temp','temperature','air_temp'])
    mapping['humidity'] = best_col_match(cols, ['hum','humidity','rh','relative_humidity'])
    mapping['timestamp'] = best_col_match(cols, ['timestamp','time','date','datetime','createddate','ts'])
    return mapping

def make_sequences(df, seq_len=24, feature_cols=None, target_col='pm2_5'):
    # Auto-detect target if missing
    if target_col not in df.columns:
        # try variants
        for alt in ['pm2_5','pm25','pm2','pm2.5']:
            if alt in df.columns:
                target_col = alt
                break
    if target_col not in df.columns:
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        if not numeric_cols:
            raise ValueError("No numeric columns found to use as target. Columns: " + ", ".join(df.columns))
        target_col = numeric_cols[0]
        print(f"Warning: target pm2.5 not found. Falling back to first numeric column: '{target_col}'")

    # determine feature columns
    if feature_cols is None:
        candidate_features = ['pm2_5','pm25','pm10','temp','temperature','humidity']
        feature_cols = [c for c in candidate_features if c in df.columns]
        if not feature_cols:
            numeric = [c for c in df.select_dtypes(include=['number']).columns.tolist() if c != target_col]
            feature_cols = numeric[:3]  # pick up to 3 numeric features

    # drop rows where target is NaN
    df = df.dropna(subset=[target_col])
    if len(df) == 0:
        return np.zeros((0, seq_len, len(feature_cols)), dtype='float32'), np.zeros((0,), dtype='float32'), feature_cols

    arr = df[feature_cols].astype('float32').values
    targ = df[target_col].astype('float32').values
    N = len(df)
    Xs = []
    Ys = []
    for i in range(seq_len, N):
        x = arr[i-seq_len:i]
        y = targ[i]
        if np.isfinite(x).all() and np.isfinite(y):
            Xs.append(x)
            Ys.append(y)
    if len(Xs) == 0:
        return np.zeros((0, seq_len, len(feature_cols)), dtype='float32'), np.zeros((0,), dtype='float32'), feature_cols
    return np.stack(Xs), np.stack(Ys), feature_cols

# ---------- main ----------
def main(args):
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(glob(str(data_dir / "*.csv")))
    if len(files) == 0:
        print("No CSV files found in", data_dir)
        return
    manifest = []
    for i, f in enumerate(files):
        print(f"Processing {f} ...")
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"Failed to read {f}: {e}")
            continue

        colmap = normalize_colnames(df)
        print("Column mapping (original -> normalized):")
        for o, n in colmap.items():
            print(f"  {o}  ->  {n}")

        mapping = guess_columns(df)
        print("Guessed mapping:", mapping)

        # timestamp handling
        tscol = mapping.get('timestamp')
        if tscol and tscol in df.columns:
            try:
                df[tscol] = pd.to_datetime(df[tscol], errors='coerce')
                df = df.dropna(subset=[tscol])
                df = df.set_index(tscol).sort_index()
                if args.freq and args.freq.lower() != 'none':
                    df = df.resample(args.freq).mean().interpolate(limit_direction='both')
            except Exception as e:
                print("Timestamp parse/resample failed:", e)
                df.index = pd.RangeIndex(len(df))
        else:
            df.index = pd.RangeIndex(len(df))

        X, Y, feats = make_sequences(df, seq_len=args.seq_len)
        out_path = out_dir / f"client_{i}.npz"
        np.savez_compressed(out_path, X=X, Y=Y, feature_cols=np.array(feats, dtype=object))
        manifest.append({
            'input_file': os.path.basename(f),
            'out_file': os.path.basename(out_path),
            'n_samples': int(X.shape[0]),
            'features': feats
        })
        print(f"Saved {out_path}  samples={X.shape[0]}  features={feats}")

    # write manifest
    with open(out_dir / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("Done. Wrote manifest for", len(manifest), "clients.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="data/clients_npz")
    parser.add_argument("--seq_len", type=int, default=24)
    parser.add_argument("--freq", default="H", help="resample frequency, e.g. H or D, or 'None' to disable")
    args = parser.parse_args()
    main(args)
