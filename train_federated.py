"""Federated training (FedAvg / FedProx) of any registered model plug-in. One subject = one client.

    python train_federated.py --model cnn_lstm --method fedavg --clients 10 --rounds 30 --local-epochs 2 --client-missingness mixed
    python train_federated.py --model cnn_lstm --method fedprox --clients 10 --rounds 30 --local-epochs 2 --client-missingness mixed --mu 0.01
"""
import sys

from src.experiments.launch import main

if __name__ == "__main__":
    sys.exit(main(federated=True))
