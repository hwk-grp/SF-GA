import numpy as np
from rdkit import Chem
from rdkit.Chem import MACCSkeys
import xgboost as xgb

_model = None

def load_model():
    global _model
    if _model is None:
        _model = xgb.XGBClassifier()
        _model.load_model("model/xgboost_pgp.json")
    return _model

def generate_fingerprints(smiles_list):
    maccs_fingerprints = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue

        maccs_fp = MACCSkeys.GenMACCSKeys(mol)
        maccs_fingerprints.append(np.array(maccs_fp))

    maccs_fingerprints = np.array(maccs_fingerprints)
    return maccs_fingerprints

def cal_target_prob(molecules, target):
    X = generate_fingerprints(molecules)
    if len(X) == 0:
        return np.array([])

    model = load_model()
    if target == 'nonsubs':
        prob = model.predict_proba(X)[:,0]
    else:
        prob = model.predict_proba(X)[:,1]
    return np.array(prob)
