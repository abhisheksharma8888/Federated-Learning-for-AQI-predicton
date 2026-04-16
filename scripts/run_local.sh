#!/usr/bin/env bash
set -e
python -m src.train --rounds 8 --clients 8 --clients-per-round 4 --sparsify-percent 0.05