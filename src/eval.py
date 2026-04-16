import numpy as np

def compute_rmse(preds, target):
    return float(np.sqrt(((preds - target) ** 2).mean()))
