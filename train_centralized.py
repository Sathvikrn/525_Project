"""Centralized training of any registered model plug-in.

    python train_centralized.py --model cnn_lstm
    python train_centralized.py --model cnn_lstm --client-missingness mixed --seed 43
"""
import sys

from src.experiments.launch import main

if __name__ == "__main__":
    sys.exit(main(federated=False))
