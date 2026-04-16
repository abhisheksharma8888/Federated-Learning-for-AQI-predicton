import argparse
import yaml
import random
import numpy as np
from .data import generate_synthetic_client_data
from .client import Client
from .server import Server


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config.yaml')
    p.add_argument('--rounds', type=int, default=None)
    p.add_argument('--clients', type=int, default=None)
    p.add_argument('--clients-per-round', type=int, default=None)
    p.add_argument('--sparsify-percent', type=float, default=None)
    return p.parse_args()


def federated_train(clients, server, rounds, clients_per_round, local_epochs, batch_size, lr, sparsify_percent):
    for r in range(1, rounds + 1):
        print(f"--- Round {r}/{rounds} ---")
        selected = random.sample(clients, min(clients_per_round, len(clients)))
        client_states = []
        for c in selected:
            c.set_shared(server.get_shared_state())
            total_params = sum(p.numel() for p in c.shared_encoder.parameters())
            global_k = max(1, int(total_params * sparsify_percent))
            shared_state, head_state = c.local_train(
                epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                sparsify_k=global_k
            )
            client_states.append(shared_state)
        server.aggregate_average(client_states)
        rmses = [c.evaluate(server.get_shared_state()) for c in clients]
        print(f"Avg RMSE across clients after round {r}: {np.mean(rmses):.4f}")


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.rounds is not None:
        cfg['rounds'] = args.rounds
    if args.clients is not None:
        cfg['num_clients'] = args.clients
    if args.clients_per_round is not None:
        cfg['clients_per_round'] = args.clients_per_round
    if args.sparsify_percent is not None:
        cfg['sparsify_percent'] = args.sparsify_percent
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    if cfg.get('use_real', False):
    	from .data_real import load_clients_npz
    	clients_data = load_clients_npz(folder=cfg.get('real_data_folder','data/clients_npz'))
    	# clients_data is a list of (X, Y) pairs
    else:
    	from .data import generate_synthetic_client_data
    	clients_data = generate_synthetic_client_data(num_clients=cfg['num_clients'], seq_len=cfg['seq_len'], n_series=cfg['n_series_per_client'])


    clients_data = generate_synthetic_client_data(
        num_clients=cfg['num_clients'],
        seq_len=cfg['seq_len'],
        n_series=cfg['n_series_per_client']
    )
    clients = [Client(i, clients_data[i]) for i in range(cfg['num_clients'])]
    server = Server(num_clients=cfg['num_clients'])
    federated_train(
        clients,
        server,
        rounds=cfg['rounds'],
        clients_per_round=cfg['clients_per_round'],
        local_epochs=cfg['local_epochs'],
        batch_size=cfg['batch_size'],
        lr=cfg['lr'],
        sparsify_percent=cfg['sparsify_percent']
    )


if __name__ == '__main__':
    main()
