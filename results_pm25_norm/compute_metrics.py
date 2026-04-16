import json
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

with open("metrics.json") as f:
    data=json.load(f)

rows=[]
for i,c in enumerate(data):

    y=np.array(c["y_orig"])
    p=np.array(c["preds_orig"])

    rmse=c["rmse"]
    mae=mean_absolute_error(y,p)
    r2=r2_score(y,p)
    mbe=np.mean(p-y)
    std=np.std(y-p)

    rows.append((i,rmse,mae,r2,mbe,std))

print("\nClient  RMSE   MAE   R2   Bias   ResidStd")
for r in rows:
    print("%d  %.2f  %.2f  %.3f  %.2f  %.2f"%r)
