"""RDKit-to-PyG dataset utilities for the graph baseline.

Each sample is a molecular graph obtained from a SMILES string.  The graph is
conditioned on its ion adduct through a separate one-hot feature vector, as
the existing fingerprint baselines are.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data, Dataset


ATOM_NUMBERS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
DEGREES = (0, 1, 2, 3, 4, 5)
FORMAL_CHARGES = (-2, -1, 0, 1, 2)
HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
)
BOND_TYPES = (
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
)


def _one_hot(value: object, choices: Iterable[object]) -> list[float]:
    """One-hot encode ``value`` with an explicit unknown bucket."""
    choices = tuple(choices)
    encoded = [0.0] * (len(choices) + 1)
    try:
        encoded[choices.index(value)] = 1.0
    except ValueError:
        encoded[-1] = 1.0
    return encoded


def _atom_features(atom: Chem.rdchem.Atom) -> list[float]:
    return (
        _one_hot(atom.GetAtomicNum(), ATOM_NUMBERS)
        + _one_hot(atom.GetTotalDegree(), DEGREES)
        + _one_hot(atom.GetFormalCharge(), FORMAL_CHARGES)
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
    )


def _bond_features(bond: Chem.rdchem.Bond) -> list[float]:
    return _one_hot(bond.GetBondType(), BOND_TYPES) + [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
        float(bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE),
    ]


NODE_FEATURE_DIM = len(_atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
BOND_FEATURE_DIM = len(_bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def smiles_to_graph(smiles: str) -> Data | None:
    """Convert a valid SMILES string into a directed PyG molecular graph."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        return None

    x = torch.tensor([_atom_features(atom) for atom in molecule.GetAtoms()], dtype=torch.float32)
    edge_indices: list[list[int]] = []
    edge_features: list[list[float]] = []
    for bond in molecule.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = _bond_features(bond)
        edge_indices.extend([[begin, end], [end, begin]])
        edge_features.extend([features, features])

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, BOND_FEATURE_DIM), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


class MoleculeGraphDataset(Dataset):
    """A PyG dataset backed by an already split pandas DataFrame."""

    def __init__(
        self,
        dataframe,
        targets: np.ndarray,
        adduct_features: np.ndarray,
        graph_cache: dict[str, Data | None],
    ) -> None:
        super().__init__()
        self.samples: list[Data] = []
        self.skipped_smiles: list[str] = []
        for row, target, adduct in zip(dataframe.itertuples(index=False), targets, adduct_features):
            smiles = getattr(row, "smile")
            if smiles not in graph_cache:
                graph_cache[smiles] = smiles_to_graph(smiles)
            graph = graph_cache[smiles]
            if graph is None:
                self.skipped_smiles.append(str(smiles))
                continue
            sample = graph.clone()
            sample.y = torch.tensor([float(target)], dtype=torch.float32)
            sample.adduct_features = torch.tensor(adduct, dtype=torch.float32).unsqueeze(0)
            self.samples.append(sample)

    def len(self) -> int:
        return len(self.samples)

    def get(self, index: int) -> Data:
        return self.samples[index]
