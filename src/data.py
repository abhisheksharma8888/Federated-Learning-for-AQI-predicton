import random
import numpy as np


def generate_synthetic_client_data(num_clients: int = 10, seq_len: int = 24, n_series: int = 1000):
    """
    Each client gets n_series sequences of length seq_len, features:
    [pollutant(t-1), temp(t), humidity(t), wind(t)], target pollutant(t).
    """
    clients_data = []
    for c in range(num_clients):
        baseline = random.uniform(10, 80)
        X = []
        Y = []
        for _ in range(n_series):
            pollutant = baseline + np.cumsum(np.random.normal(0, 1, seq_len)) * 0.1
            temperature = 15 + 10 * np.sin(np.linspace(0, 2 * np.pi, seq_len)) + np.random.normal(0, 1, seq_len)
            humidity = 50 + 20 * np.cos(np.linspace(0, 2 * np.pi, seq_len)) + np.random.normal(0, 2, seq_len)
            wind = np.abs(np.random.normal(2, 1, seq_len))
            seq_x = []
            seq_y = []
            for t in range(1, seq_len):
                feat = [pollutant[t - 1], temperature[t], humidity[t], wind[t]]
                seq_x.append(feat)
                seq_y.append(pollutant[t])
            X.append(np.array(seq_x))
            Y.append(np.array(seq_y))
        X = np.array(X).astype("float32")
        Y = np.array(Y).astype("float32")
        clients_data.append((X, Y))
    return clients_data
