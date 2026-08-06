"""Run the fixed SMILES graph-neural-network baseline."""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

from src.FileManager import PrepareGNNData
from src.GNNTrainer import GNNTrainer


if __name__ == "__main__":
    PrepareGNNData()
    GNNTrainer()
