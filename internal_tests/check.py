import glob, numpy as np
files = sorted(glob.glob(r"D:\project\data\clients_npz\client_*.npz"))

vals=[]
for f in files:
    with np.load(f, allow_pickle=True) as d:
        vals.append(d['Y'])
all_y = np.concatenate(vals)
print("Min:", all_y.min(), "Max:", all_y.max(), "Mean:", all_y.mean(), "Std:", all_y.std())