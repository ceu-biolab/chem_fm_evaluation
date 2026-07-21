"""Training and evaluation functions for the molecular GNN baseline."""

from __future__ import annotations

import csv
import json
import os
import random

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.linear_model import LinearRegression
from sktime.performance_metrics.forecasting import (
    mean_squared_percentage_error,
    median_absolute_percentage_error,
)
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm

from src.GNNTrainer_extra.dataset import BOND_FEATURE_DIM, NODE_FEATURE_DIM, MoleculeGraphDataset
from src.GNNTrainer_extra.model import MolecularGNN


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loader(dataset, batch_size: int, shuffle: bool) -> DataLoader:
    if not len(dataset):
        raise ValueError("A fold has no valid molecular graphs after SMILES validation.")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _predict(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            predictions.append(model(batch).cpu().numpy())
            targets.append(batch.y.view(-1).cpu().numpy())
    return np.concatenate(predictions), np.concatenate(targets)


def _evaluate_and_save(model, loaders, y_scaler, fold_dir: str, fold: int, device: torch.device) -> None:
    all_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name, loader in loaders.items():
        predicted_scaled, target_scaled = _predict(model, loader, device)
        predictions = y_scaler.inverse_transform(predicted_scaled.reshape(-1, 1)).ravel()
        targets = y_scaler.inverse_transform(target_scaled.reshape(-1, 1)).ravel()
        all_predictions[split_name] = (targets, predictions)
        np.savetxt(
            os.path.join(fold_dir, f"{split_name}_predictions.csv"),
            np.column_stack([targets, predictions]),
            delimiter=",",
            header="target,prediction",
            comments="",
        )

    targets, predictions = all_predictions["test"]
    # The existing LR/MLP reports this fitted-line R² rather than the usual
    # r2_score(target, prediction). Keep that definition here so the table is
    # directly comparable with its historical values.
    fitted_line = LinearRegression().fit(targets.reshape(-1, 1), predictions.reshape(-1, 1))
    fitted_predictions = fitted_line.predict(targets.reshape(-1, 1)).ravel()
    metrics = {
        "MAE": mean_absolute_error(targets, predictions),
        "MedAE": median_absolute_error(targets, predictions),
        "MSE": mean_squared_error(targets, predictions),
        "R²": r2_score(predictions, fitted_predictions),
        "MAPE(%)": mean_absolute_percentage_error(targets, predictions),
        "MSPE(%)": mean_squared_percentage_error(targets, predictions),
        "MedAPE(%)": median_absolute_percentage_error(targets, predictions),
    }
    evaluation_path = os.path.join(f"{fold_dir[:-6]}_results.csv")
    write_header = not os.path.exists(evaluation_path)
    with open(evaluation_path, "a", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(["Fold", *metrics])
        writer.writerow([fold + 1, *[f"{value:.4f}" for value in metrics.values()]])


def train_gnn_fold(
    train_df,
    validation_df,
    test_df,
    train_targets: np.ndarray,
    validation_targets: np.ndarray,
    test_targets: np.ndarray,
    train_adducts: np.ndarray,
    validation_adducts: np.ndarray,
    test_adducts: np.ndarray,
    y_scaler,
    adduct_encoder,
    fold: int,
    fold_dir: str,
    graph_cache: dict,
) -> None:
    """Train one fold and emit artifacts compatible with existing result folders."""
    set_seed(42 + fold)
    os.makedirs(fold_dir, exist_ok=True)
    datasets = {
        "train": MoleculeGraphDataset(train_df, train_targets, train_adducts, graph_cache),
        "val": MoleculeGraphDataset(validation_df, validation_targets, validation_adducts, graph_cache),
        "test": MoleculeGraphDataset(test_df, test_targets, test_adducts, graph_cache),
    }
    skipped = {name: len(dataset.skipped_smiles) for name, dataset in datasets.items()}
    with open(os.path.join(fold_dir, "data_quality.json"), "w") as handle:
        json.dump({"invalid_smiles_skipped": skipped}, handle, indent=2)

    loaders = {
        "train": _loader(datasets["train"], 64, shuffle=True),
        "val": _loader(datasets["val"], 64, shuffle=False),
        "test": _loader(datasets["test"], 64, shuffle=False),
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MolecularGNN(
        NODE_FEATURE_DIM,
        BOND_FEATURE_DIM,
        train_adducts.shape[1],
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.2, patience=25, min_lr=5e-6)
    loss_function = nn.L1Loss()

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    progress_bar = tqdm(
        range(1, 501),
        desc=f"GNN fold {fold + 1}",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in progress_bar:
        model.train()
        running_loss, seen = 0.0, 0
        for batch in loaders["train"]:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch), batch.y.view(-1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch.num_graphs
            seen += batch.num_graphs

        validation_predictions, validation_targets_scaled = _predict(model, loaders["val"], device)
        validation_loss = float(np.mean(np.abs(validation_predictions - validation_targets_scaled)))
        scheduler.step(validation_loss)
        history.append({"epoch": epoch, "train_mae": running_loss / seen, "val_mae": validation_loss})
        progress_bar.set_postfix(
            train_mae=f"{running_loss / seen:.4f}",
            val_mae=f"{validation_loss:.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.1e}",
        )
        if validation_loss < best_validation_loss - 0.001:
            best_validation_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 75:
                progress_bar.set_postfix_str("early stopping")
                break
    progress_bar.close()

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(fold_dir, "model.pt"))
    joblib.dump(y_scaler, os.path.join(fold_dir, "y_scaler.pkl"))
    joblib.dump(adduct_encoder, os.path.join(fold_dir, "adduct_encoder.pkl"))
    with open(os.path.join(fold_dir, "log.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch", "train_mae", "val_mae"))
        writer.writeheader()
        writer.writerows(history)
    _evaluate_and_save(model, loaders, y_scaler, fold_dir, fold, device)
