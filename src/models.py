import torch
import torch.nn as nn


class SharedEncoder(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=32, num_layers=1):
        super().__init__()
        self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim,
                          num_layers=num_layers, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, x):
        out, _ = self.gru(x)
        return out[:, -1, :]


class LocalHead(nn.Module):
    def __init__(self, in_dim=32, out_dim=1):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, max(8, in_dim // 2)),
            nn.ReLU(),
            nn.Linear(max(8, in_dim // 2), out_dim)
        )

    def forward(self, x):
        return self.fc(x).squeeze(-1)
