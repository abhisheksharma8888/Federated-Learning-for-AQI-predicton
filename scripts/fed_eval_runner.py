#!/usr/bin/env python3
# scripts/fed_eval_runner.py
#
# Federated evaluation on normalized client npz files.
# Expects files like: data/clients_npz_splits_norm/client_*.npz
# with keys:
#   X_train, Y_train, X_test, Y_test  (normalized)
#   target_mean, target_std           (scalars)
#   feature_cols                      (object array)

import os
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


class SharedEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_layers=1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        self.hidden_dim = hidden_dim

    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        out, _ = self.gru(x)
        return out[:, -1, :]   # (batch, hidden_dim)


class LocalHead(nn.Module):
    def __init__(self, in_dim=32, out_dim=1):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, max(8, in_dim // 2)),
            nn.ReLU(),
            nn.Linear(max(8, in_dim // 2), out_dim)
        )

    def forward(self, z):
        return self.fc(z).squeeze(-1)   # (batch,)



def load_clients(folder: Path):
    files = sorted(glob.glob(str(folder / "client_*.npz")))
    clients = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        Xtr = d["X_train"].astype(np.float32)
        Ytr = d["Y_train"].astype(np.float32)
        Xte = d["X_test"].astype(np.float32)
        Yte = d["Y_test"].astype(np.float32)
        feat = list(d["feature_cols"])

        target_mean = float(d["target_mean"])
        target_std = float(d["target_std"])

        clients.append(
            {
                "file": f,
                "Xtr": Xtr,
                "Ytr": Ytr,
                "Xte": Xte,
                "Yte": Yte,
                "feat": feat,
                "target_mean": target_mean,
                "target_std": target_std,
            }
        )
    return clients


def client_local_update(
    Xtr,
    Ytr,
    shared_state,
    input_dim,
    epochs=3,
    lr=1e-3,
    sparsify_percent=0.05,
):
    device = torch.device("cpu")

    shared = SharedEncoder(input_dim).to(device)
    shared.load_state_dict(shared_state)
    head = LocalHead().to(device)

    params = list(shared.parameters()) + list(head.parameters())
    opt = optim.Adam(params, lr=lr)
    loss_fn = nn.MSELoss()

    X = torch.from_numpy(Xtr).to(device)
    Y = torch.from_numpy(Ytr).to(device)

    if X.numel() == 0:
        return shared.state_dict()

    for _ in range(epochs):
        opt.zero_grad()
        z = shared(X)
        preds = head(z)
        loss = loss_fn(preds, Y)
        loss.backward()

        # Optional gradient sparsification on shared encoder
        if sparsify_percent < 1.0:
            for _, p in shared.named_parameters():
                if p.grad is None:
                    continue
                g = p.grad.view(-1)
                k = max(1, int(np.ceil(sparsify_percent * g.numel())))
                vals = g.abs().detach().cpu().numpy()
                thresh = np.partition(vals, -k)[-k]
                mask = (g.abs() >= thresh).float()
                g.mul_(mask)

        opt.step()

    return shared.state_dict()


def federated_train(
    clients,
    rounds=30,
    local_epochs=3,
    lr=1e-3,
    sparsify_percent=0.05,
):
    if not clients:
        print("No clients")
        return None

    input_dim = clients[0]["Xtr"].shape[2]
    device = torch.device("cpu")

    server_shared = SharedEncoder(input_dim).to(device)
    server_state = {k: v.cpu().clone() for k, v in server_shared.state_dict().items()}

    # Federated rounds
    for r in range(rounds):
        updates = []
        for c in clients:
            up = client_local_update(
                c["Xtr"],
                c["Ytr"],
                server_state,
                input_dim,
                epochs=local_epochs,
                lr=lr,
                sparsify_percent=sparsify_percent,
            )
            updates.append(up)

        # FedAvg: average client states
        new_state = {}
        for k in server_state.keys():
            new_state[k] = sum([u[k] for u in updates]) / len(updates)
        server_state = new_state

    # Evaluation per client (with local personalization head)
    per_client_results = []
    for c in clients:
        shared = SharedEncoder(input_dim)
        shared.load_state_dict(server_state)

        head = LocalHead()
        opt = optim.Adam(head.parameters(), lr=1e-3)
        loss_fn = nn.MSELoss()

        Xtr = torch.from_numpy(c["Xtr"])
        Ytr = torch.from_numpy(c["Ytr"])

        # Personalize head on train set
        for _ in range(50):
            opt.zero_grad()
            with torch.no_grad():
                ztr = shared(Xtr)
            preds = head(ztr)
            loss = loss_fn(preds, Ytr)
            loss.backward()
            opt.step()

        # Evaluate on test set (normalized space)
        Xte = torch.from_numpy(c["Xte"])
        Yte = torch.from_numpy(c["Yte"])

        with torch.no_grad():
            zte = shared(Xte)
            preds_norm = head(zte).numpy() if len(Xte) > 0 else np.array([])
            ytrue_norm = Yte.numpy() if len(Yte) > 0 else np.array([])

        # Inverse normalization to original scale
        tm = c["target_mean"]
        ts = c["target_std"] if c["target_std"] != 0 else 1.0

        preds_orig = preds_norm * ts + tm
        ytrue_orig = ytrue_norm * ts + tm

        if ytrue_orig.size == 0:
            rmse = float("nan")
        else:
            rmse = float(np.sqrt(((preds_orig - ytrue_orig) ** 2).mean()))

        per_client_results.append(
            {
                "file": c["file"],
                "rmse": rmse,
                "preds_orig": preds_orig.tolist(),
                "y_orig": ytrue_orig.tolist(),
                "target_mean": tm,
                "target_std": ts,
            }
        )

    return per_client_results


def main(args):
    clients_dir = Path(args.clients_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clients = load_clients(clients_dir)
    if not clients:
        print("No clients found in", clients_dir)
        return

    print("Loaded", len(clients), "clients from", clients_dir)

    results = federated_train(
        clients,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        lr=args.lr,
        sparsify_percent=args.sparsify_percent,
    )

    rmses = [
        r["rmse"]
        for r in results
        if r["rmse"] is not None and not np.isnan(r["rmse"])
    ]
    mean_rmse = float(np.mean(rmses)) if rmses else float("nan")

    summary = {"mean_rmse": mean_rmse, "per_client": rmses}
    print("Test RMSE per client:", rmses)
    print("Mean test RMSE:", mean_rmse)

    # Save per-client predictions and plots
    with open(out_dir / "per_client.json", "w") as fh:
        json.dump(results, fh, indent=2)
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    for i, r in enumerate(results):
        y = np.array(r["y_orig"])
        p = np.array(r["preds_orig"])
        if y.size == 0:
            continue
        plt.figure(figsize=(6, 3))
        plt.plot(y, label="true")
        plt.plot(p, label="pred")
        plt.title(f"client {i} rmse={r['rmse']:.3f}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"client_{i}.png")
        plt.close()

    print("Done. Summary saved to", out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--clients_dir",
        default="data/clients_npz_splits_norm",
        help="Folder with client_*.npz normalized files",
    )
    p.add_argument(
        "--out_dir",
        default="results_pm25_norm",
        help="Output folder for plots and summary",
    )
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--local_epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sparsify_percent", type=float, default=1.0)  # 1.0 = no sparsification
    args = p.parse_args()
    main(args)