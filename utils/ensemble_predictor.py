from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
MODEL_DIR = os.path.join(REPO_ROOT, "models")

XGB_SPEC = (
    ("MACCS", "MACCS.json"),
    ("ECFP4", "ECFP4.json"),
    ("Descriptor", "Descriptor.json"),
)
ENSEMBLE_SPEC = XGB_SPEC + (("AttentiveFP", "AttentiveFP.pth"),)

ECFP4_BITS = 2048
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=ECFP4_BITS)
DESCRIPTOR_FUNCS = dict(Descriptors._descList)

models_cache: Optional[Dict[str, xgb.XGBClassifier]] = None
feature_names_cache: Dict[str, List[str]] = {}


def load_models() -> Dict[str, xgb.XGBClassifier]:
    global models_cache
    if models_cache is None:
        loaded = {}
        for name, filename in XGB_SPEC:
            model = xgb.XGBClassifier()
            model.load_model(os.path.join(MODEL_DIR, filename))
            loaded[name] = model
            saved = model.get_booster().feature_names
            feature_names_cache[name] = list(saved) if saved else []
        models_cache = loaded
    return models_cache


def maccs_frame(mols) -> pd.DataFrame:
    rows = [np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8) for mol in mols]
    return pd.DataFrame(np.vstack(rows), columns=[f"maccs_{i}" for i in range(167)])


def ecfp4_frame(mols) -> pd.DataFrame:
    rows = [np.array(MORGAN.GetFingerprint(mol), dtype=np.uint8) for mol in mols]
    return pd.DataFrame(np.vstack(rows), columns=[f"bit_{i}" for i in range(ECFP4_BITS)])


def descriptor_frame(mols, columns: Sequence[str]) -> pd.DataFrame:
    rows = []
    for mol in mols:
        values = []
        for column in columns:
            func = DESCRIPTOR_FUNCS.get(column)
            if func is None:
                values.append(np.nan)
                continue
            try:
                values.append(float(func(mol)))
            except Exception:
                values.append(np.nan)
        rows.append(values)
    frame = pd.DataFrame(rows, columns=list(columns))
    return frame.replace([np.inf, -np.inf], np.nan)


def model_probabilities(smiles_list: Sequence[str], target: str = "nonsubs") -> Dict[str, np.ndarray]:
    models = load_models()
    mols = [Chem.MolFromSmiles(smiles) for smiles in smiles_list]
    if any(mol is None for mol in mols):
        raise ValueError("model_probabilities accepts valid SMILES only.")

    column = 0 if target == "nonsubs" else 1
    out = {}
    for name, _ in XGB_SPEC:
        columns = feature_names_cache[name]
        if name == "MACCS":
            frame = maccs_frame(mols)
            if columns:
                frame = frame.reindex(columns=columns, fill_value=0)
        elif name == "ECFP4":
            frame = ecfp4_frame(mols)[columns]
        else:
            frame = descriptor_frame(mols, columns)
        out[name] = models[name].predict_proba(frame)[:, column]

    from utils.attentivefp_predictor import predict_proba as _attfp_predict

    out["AttentiveFP"] = _attfp_predict(list(smiles_list), target=target)
    return out


def predict(smiles_list: Sequence[str], target: str = "nonsubs") -> np.ndarray:
    smiles_list = list(smiles_list)
    if not smiles_list:
        return np.zeros(0, dtype=np.float64)

    valid_idx, valid_smiles = [], []
    for index, smiles in enumerate(smiles_list):
        if smiles and Chem.MolFromSmiles(smiles) is not None:
            valid_idx.append(index)
            valid_smiles.append(smiles)

    scores = np.zeros(len(smiles_list), dtype=np.float64)
    if not valid_smiles:
        return scores

    per_model = model_probabilities(valid_smiles, target=target)
    stacked = np.vstack([per_model[name] for name, _ in ENSEMBLE_SPEC])
    scores[np.asarray(valid_idx)] = np.nanmean(stacked, axis=0)
    return scores

