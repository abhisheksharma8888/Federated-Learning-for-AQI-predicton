import numpy as np
import torch
import torch.optim as optim
from .models import SharedEncoder, LocalHead
from .sparsify import topk_sparsify_tensor


class Client:
    def __init__(self, client_id: int, data, device='cpu'):
        self.id = client_id
        self.device = device
        self.X, self.Y = data
        self.shared_encoder = None
        self.local_head = LocalHead()
        self.local_head.to(self.device)
        self.criterion = torch.nn.MSELoss()

    def set_shared(self, shared_state):
        self.shared_encoder = SharedEncoder()
        self.shared_encoder.load_state_dict(shared_state)
        self.shared_encoder.to(self.device)

    def local_train(self, epochs=1, batch_size=32, lr=1e-3, sparsify_k=None):
        self.shared_encoder.train()
        self.local_head.train()
        opt = optim.Adam(list(self.shared_encoder.parameters()) + list(self.local_head.parameters()), lr=lr)
        n = self.X.shape[0]
        idx = np.arange(n)
        for e in range(epochs):
            np.random.shuffle(idx)
            for i in range(0, n, batch_size):
                batch_idx = idx[i:i + batch_size]
                bx = torch.tensor(self.X[batch_idx], device=self.device)
                by = torch.tensor(self.Y[batch_idx], device=self.device)
                emb = self.shared_encoder(bx)
                preds = self.local_head(emb)
                target = by[:, -1]
                loss = self.criterion(preds, target)
                opt.zero_grad()
                loss.backward()
                if sparsify_k is not None:
                    for name, p in self.shared_encoder.named_parameters():
                        if p.grad is None:
                            continue
                        p.grad = topk_sparsify_tensor(p.grad.detach(), sparsify_k).to(p.grad.device)
                opt.step()
        return self.shared_encoder.state_dict(), self.local_head.state_dict()

    def evaluate(self, shared_state):
        """
        Evaluate using given shared encoder state and the client's local head.
        If the client's shared_encoder hasn't been set yet, create it and load the state.
        Returns RMSE on client's data (prediction for last timestep).
        """
        # Ensure shared_encoder exists and has the latest server weights
        if self.shared_encoder is None:
            self.shared_encoder = SharedEncoder()
        self.shared_encoder.load_state_dict(shared_state)
        self.shared_encoder.to(self.device)
        self.shared_encoder.eval()
        self.local_head.eval()
        with torch.no_grad():
            bx = torch.tensor(self.X, device=self.device)
            by = torch.tensor(self.Y, device=self.device)
            emb = self.shared_encoder(bx)
            preds = self.local_head(emb).cpu().numpy()
            target = by[:, -1].cpu().numpy()
            mse = ((preds - target) ** 2).mean()
            return float(np.sqrt(mse))
