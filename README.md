# FedPer + Top-k Sparsification (Prototype)


This project is a prototype to demonstrate personalization in federated learning (FedPer)
combined with communication-efficient top-k gradient sparsification.


Features
- Shared GRU encoder (server)
- Personalized local heads (clients)
- Top-k sparsification of gradients before upload
- Synthetic data generator (no physical sensors needed)
- Simple simulation of federated rounds (server + multiple clients)


## Quick start


1. Create virtual environment


```bash
python -m venv venv
source venv/bin/activate # on Windows: venv\Scripts\activate
pip install -r requirements.txt

2. Run locally
python -m src.train --rounds 8 --clients 8 --clients-per-round 4 --sparsify-percent 0.05

3. Run Tests
pytest -q

