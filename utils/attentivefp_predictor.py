from __future__ import annotations

import contextlib
import io
import os
import sys
from typing import List, Optional, Sequence

import numpy as np
from rdkit import Chem

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
MODEL_DIR = os.path.join(REPO_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "AttentiveFP.pth")

CHUNK_SIZE = 256

model_cache = None
torch_module = None
smiles_dicts_fn = None
smiles_array_fn = None


def import_attentivefp():
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    from models.attentivefp import (
        Fingerprint,
        get_smiles_array,
        get_smiles_dicts,
        num_atom_features,
        num_bond_features,
    )
    return (Fingerprint, num_atom_features, num_bond_features,
            get_smiles_array, get_smiles_dicts)


def ensure_loaded():
    global model_cache, torch_module, smiles_dicts_fn, smiles_array_fn
    if model_cache is not None:
        return model_cache

    import torch

    (Fingerprint, num_atom_features, num_bond_features,
     get_smiles_array, get_smiles_dicts) = import_attentivefp()

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    params = checkpoint["params"]

    model = Fingerprint(
        radius=params["radius"],
        T=params["T"],
        input_feature_dim=num_atom_features(),
        input_bond_dim=num_bond_features(),
        fingerprint_dim=params["fingerprint_dim"],
        output_units_num=2,
        p_dropout=params["p_dropout"],
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    torch_module = torch
    smiles_dicts_fn = get_smiles_dicts
    smiles_array_fn = get_smiles_array
    model_cache = model
    return model_cache


def featurize(smiles_chunk: Sequence[str]):
    with contextlib.redirect_stdout(io.StringIO()):
        dicts = smiles_dicts_fn(list(smiles_chunk))
        keys = dicts["smiles_to_atom_mask"]

        kept_index, kept_smiles = [], []
        for index, smiles in enumerate(smiles_chunk):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
            if canonical in keys or smiles in keys:
                kept_index.append(index)
                kept_smiles.append(smiles)

        if not kept_smiles:
            return None, []
        arrays = smiles_array_fn(kept_smiles, dicts)[:5]
    return arrays, kept_index


def trim_to_own_size(arrays, row: int, n_atoms: int, n_bonds: int):
    x_atom, x_bonds, x_atom_idx, x_bond_idx, x_mask = arrays
    pad_atom = x_atom.shape[1] - 1
    pad_bond = x_bonds.shape[1] - 1

    atom = x_atom[row, : n_atoms + 1]
    bonds = x_bonds[row, : n_bonds + 1]
    atom_idx = np.where(x_atom_idx[row, : n_atoms + 1] == pad_atom,
                        n_atoms, x_atom_idx[row, : n_atoms + 1])
    bond_idx = np.where(x_bond_idx[row, : n_atoms + 1] == pad_bond,
                        n_bonds, x_bond_idx[row, : n_atoms + 1])
    mask = x_mask[row, : n_atoms + 1]
    return atom, bonds, atom_idx, bond_idx, mask


def predict_proba(smiles_list: Sequence[str], target: str = "nonsubs") -> np.ndarray:
    smiles_list = list(smiles_list)
    out = np.full(len(smiles_list), np.nan, dtype=np.float64)
    if not smiles_list:
        return out

    model = ensure_loaded()
    torch = torch_module
    column = 0 if target == "nonsubs" else 1

    for start in range(0, len(smiles_list), CHUNK_SIZE):
        chunk = smiles_list[start:start + CHUNK_SIZE]
        arrays, kept_index = featurize(chunk)
        if not kept_index:
            continue

        x_mask = arrays[4]
        for row, index in enumerate(kept_index):
            n_atoms = int(round(float(x_mask[row].sum())))
            n_bonds = Chem.MolFromSmiles(chunk[index]).GetNumBonds()
            trimmed = trim_to_own_size(arrays, row, n_atoms, n_bonds)
            with torch.no_grad():
                _, logits = model(
                    torch.FloatTensor(trimmed[0].astype(np.float32)[None]),
                    torch.FloatTensor(trimmed[1].astype(np.float32)[None]),
                    torch.LongTensor(trimmed[2].astype(np.int64)[None]),
                    torch.LongTensor(trimmed[3].astype(np.int64)[None]),
                    torch.FloatTensor(trimmed[4].astype(np.float32)[None]),
                )
                out[start + index] = float(torch.softmax(logits, dim=1)[0, column])

    return out

