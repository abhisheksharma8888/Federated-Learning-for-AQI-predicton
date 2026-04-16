import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score

# ===============================
# Load data
# ===============================
with open("metrices.json") as f:
    data = json.load(f)

rmse=[]
mae=[]
r2=[]
all_actual=[]
all_pred=[]
all_residuals=[]

# ===============================
# Process per client
# ===============================
for i,client in enumerate(data):

    y=np.array(client["y_orig"])
    p=np.array(client["preds_orig"])

    rmse.append(client["rmse"])
    mae.append(mean_absolute_error(y,p))
    r2.append(r2_score(y,p))

    residual=y-p
    all_residuals.extend(residual)
    all_actual.extend(y)
    all_pred.extend(p)

    # Scatter per client
    plt.figure()
    plt.scatter(y,p)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"Client {i} Prediction Scatter")
    plt.savefig(f"fig_scatter_client_{i}.png")

# ===============================
# Global Metrics Plots
# ===============================

# RMSE Bar
plt.figure()
plt.bar(range(len(rmse)), rmse)
plt.title("RMSE per Client")
plt.xlabel("Client")
plt.ylabel("RMSE")
plt.savefig("fig_rmse_bar.png")

# MAE Bar
plt.figure()
plt.bar(range(len(mae)), mae)
plt.title("MAE per Client")
plt.savefig("fig_mae_bar.png")

# R2 Bar
plt.figure()
plt.bar(range(len(r2)), r2)
plt.title("R2 per Client")
plt.savefig("fig_r2_bar.png")

# Residual Histogram
plt.figure()
plt.hist(all_residuals,bins=20)
plt.title("Residual Distribution")
plt.savefig("fig_residual_hist.png")

# Residual Box
plt.figure()
sns.boxplot(data=all_residuals)
plt.title("Residual Boxplot")
plt.savefig("fig_residual_box.png")

# Global Scatter
plt.figure()
plt.scatter(all_actual,all_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Global Prediction Scatter")
plt.savefig("fig_global_scatter.png")

# RMSE Heatmap
plt.figure()
sns.heatmap(np.array(rmse).reshape(1,-1),annot=True)
plt.title("Client RMSE Heatmap")
plt.savefig("fig_rmse_heatmap.png")

print("All research figures generated.")
