import glob, numpy as np

files = sorted(glob.glob("data/clients_npz/client_*.npz"))
vals = []

for f in files:
    with np.load(f, allow_pickle=True) as d:
        y = d['Y']
        if y.size > 0:
            vals.append(y)

if not vals:
    print("No target values found.")
else:
    all_y = np.concatenate(vals)
    print("count:", all_y.size)
    print("min/mean/median/max/std:",
          np.nanmin(all_y),
          np.nanmean(all_y),
          np.nanmedian(all_y),
          np.nanmax(all_y),
          np.nanstd(all_y))

    baseline = np.sqrt(((all_y - np.mean(all_y))**2).mean())
    print("Global-mean baseline RMSE:", baseline)
