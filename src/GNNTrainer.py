"""Training orchestration for the SMILES graph-neural-network baseline."""

from __future__ import annotations

import csv
import os

import numpy as np
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.CCSTrainer import CCSTrainer
from src.GNNTrainer_extra.train import train_gnn_fold


class GNNTrainer:
    """Train the graph baseline with the same split strategy as ``CCSTrainer``."""

    DATASET_CONFIGS = (
        {"train_val": ["ccsbase"], "test": "ccsbase"},
        {"train_val": ["ccsbase"], "test": "metlinccs"},
        {"train_val": ["metlinccs"], "test": "ccsbase"},
        {"train_val": ["metlinccs"], "test": "metlinccs"},
        {"train_val": ["mobility"], "test": "mobility"},
        {"train_val": ["smrt"], "test": "smrt"},
    )

    SCENARIO_LABELS = {
        "train_val_ccsbase_test_ccsbase": "CCSBase → CCSBase",
        "train_val_ccsbase_test_metlinccs": "CCSBase → METLIN",
        "train_val_metlinccs_test_ccsbase": "METLIN → CCSBase",
        "train_val_metlinccs_test_metlinccs": "METLIN → METLIN",
        "train_val_mobility_test_mobility": "Mobility → Mobility",
        "train_val_smrt_test_smrt": "SMRT → SMRT",
    }

    def __init__(self) -> None:
        self.csv_filepath = "resources/all_datasets_gnn.csv"
        self.results_folder = "results/gnn"
        if not os.path.exists(self.csv_filepath):
            raise FileNotFoundError(
                f"{self.csv_filepath} is required. Run PrepareGNNData before training the GNN."
            )
        self.graph_cache = {}
        os.makedirs(self.results_folder, exist_ok=True)
        self.training()

    def training(self) -> None:
        columns = {
            "dataset": "dataset",
            "id": "inchi",
            "smile": "smile",
            "adduct": "adduct",
            "target": "ccs",
        }
        folders = {"resources": "resources", "results": "results"}
        for config in self.DATASET_CONFIGS:
            train_val_dbs, test_db = config["train_val"], config["test"]
            print(f"GNN: train_val={train_val_dbs}, test={test_db}")
            dataframe = CCSTrainer._process_dataset(self.csv_filepath, train_val_dbs, test_db, columns)
            target_column = columns["target"]
            if train_val_dbs[0] == "smrt":
                dataframe = dataframe[dataframe[target_column] >= 300].reset_index(drop=True)
            elif train_val_dbs[0] == "mobility":
                dataframe = dataframe[np.abs(dataframe[target_column]) <= 4500].reset_index(drop=True)

            train_dfs, validation_dfs, test_dfs = CCSTrainer._kfold_split(
                train_val_dbs, test_db, dataframe, folders, columns
            )
            experiment = f"train_val_{'_'.join(train_val_dbs)}_test_{test_db}"
            fold_prefix = os.path.join(self.results_folder, experiment)
            results_path = f"{fold_prefix}_results.csv"
            if os.path.exists(results_path):
                os.remove(results_path)

            for fold, (train_df, validation_df, test_df) in enumerate(zip(train_dfs, validation_dfs, test_dfs)):
                self._train_fold(train_df, validation_df, test_df, fold, fold_prefix)
            mae, mae_standard_deviation = self._write_final_metrics(fold_prefix)
            print(
                f"  - Final GNN MAE ({experiment}): "
                f"{mae:.4f} ± {mae_standard_deviation:.4f}"
            )
        self.write_mae_summary(self.results_folder)

    @classmethod
    def write_mae_summary(cls, results_folder: str) -> str:
        """Write fold-level and aggregate MAE values for every completed scenario."""
        summary_path = os.path.join(results_folder, "mae_summary.txt")
        lines = ["GNN MAE summary", "=" * 15, ""]
        for experiment, label in cls.SCENARIO_LABELS.items():
            csv_path = os.path.join(results_folder, f"{experiment}_results.csv")
            if not os.path.exists(csv_path):
                continue
            with open(csv_path, newline="") as handle:
                rows = list(csv.DictReader(handle))
            fold_maes = [float(row["MAE"]) for row in rows if row["Fold"] != "Total"]
            if not fold_maes:
                continue
            mean_mae = float(np.mean(fold_maes))
            standard_deviation = float(np.std(fold_maes, ddof=1)) if len(fold_maes) > 1 else 0.0
            lines.append(label)
            for fold, mae in enumerate(fold_maes, start=1):
                lines.append(f"  Fold {fold}: {mae:.4f}")
            lines.append(f"  Mean ± SD: {mean_mae:.4f} ± {standard_deviation:.4f}")
            lines.append("")
        with open(summary_path, "w") as handle:
            handle.write("\n".join(lines))
        print(f"  - MAE summary written to {summary_path}")
        return summary_path

    def _train_fold(self, train_df, validation_df, test_df, fold: int, fold_prefix: str) -> None:
        target_scaler = RobustScaler()
        train_targets = target_scaler.fit_transform(train_df[["ccs"]]).ravel()
        validation_targets = target_scaler.transform(validation_df[["ccs"]]).ravel()
        test_targets = target_scaler.transform(test_df[["ccs"]]).ravel()

        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        train_adducts = encoder.fit_transform(train_df[["adduct"]].fillna("[none]"))
        validation_adducts = encoder.transform(validation_df[["adduct"]].fillna("[none]"))
        test_adducts = encoder.transform(test_df[["adduct"]].fillna("[none]"))
        fold_dir = f"{fold_prefix}_fold{fold + 1}"
        print(f"  - Training GNN fold {fold + 1}")
        train_gnn_fold(
            train_df,
            validation_df,
            test_df,
            train_targets,
            validation_targets,
            test_targets,
            train_adducts,
            validation_adducts,
            test_adducts,
            target_scaler,
            encoder,
            fold,
            fold_dir,
            self.graph_cache,
        )

    @staticmethod
    def _write_final_metrics(fold_prefix: str) -> tuple[float, float]:
        """Append mean ± sample-standard-deviation, matching CCSTrainer output."""
        csv_path = f"{fold_prefix}_results.csv"
        with open(csv_path, newline="") as handle:
            rows = list(csv.reader(handle))
        if len(rows) <= 1:
            raise ValueError(f"No fold metrics were written to {csv_path}.")
        values = np.asarray(rows[1:], dtype=float)[:, 1:]
        means = np.mean(values, axis=0)
        standard_deviations = np.std(values, axis=0, ddof=1)
        with open(csv_path, "a", newline="") as handle:
            csv.writer(handle).writerow(
                ["Total", *[f"{mean:.4f}±{std:.4f}" for mean, std in zip(means, standard_deviations)]]
            )
        return float(means[0]), float(standard_deviations[0])
