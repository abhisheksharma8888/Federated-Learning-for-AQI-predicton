import copy
import torch
from .models import SharedEncoder


class Server:
    def __init__(self, num_clients: int, device='cpu'):
        self.shared_encoder = SharedEncoder()
        self.device = device
        self.num_clients = num_clients

    def get_shared_state(self):
        return copy.deepcopy(self.shared_encoder.state_dict())

    def aggregate_average(self, client_states, weights=None):
        if weights is None:
            weights = [1.0 / len(client_states)] * len(client_states)
        agg_state = {}
        for k in client_states[0].keys():
            agg_state[k] = None
        for st, w in zip(client_states, weights):
            for k, v in st.items():
                vt = v.clone() if hasattr(v, "clone") else torch.tensor(v)
                vt = vt.to(self.device).float() * float(w)
                if agg_state[k] is None:
                    agg_state[k] = vt
                else:
                    agg_state[k] = agg_state[k] + vt
        load_state = {k: agg_state[k].cpu() for k in agg_state}
        self.shared_encoder.load_state_dict(load_state)
