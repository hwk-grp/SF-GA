import numpy as np
from functools import lru_cache
from typing import Optional, Tuple, Any
from numpy import ndarray, dtype
from rdkit import Chem
from rdkit.Chem import MACCSkeys


@lru_cache(maxsize=50000)
def mol_to_fp(smiles: str) -> Optional[np.ndarray]:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None

    fp = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros(167, dtype=np.float32)
    for bit in fp.GetOnBits():
        if bit < arr.size:
            arr[bit] = 1.0
    return arr


def compute_synergy_weight_vectors(fp, sg_matrix, og_matrix) -> Tuple[np.ndarray, np.ndarray]:
    if len(sg_matrix) > 0:
        sg_weight = fp @ sg_matrix.astype(np.float32, copy=False)
    else:
        sg_weight = np.zeros(len(fp), dtype=np.float32)

    if len(og_matrix) > 0:
        og_weight = fp @ og_matrix.astype(np.float32, copy=False)
    else:
        og_weight = np.zeros(len(fp), dtype=np.float32)
    return sg_weight, og_weight

def synergy_scoring(fps, sg_weight, og_weight) -> ndarray[Any, dtype[Any]]:
    if isinstance(fps, np.ndarray) and fps.ndim == 2:
        fp = fps.astype(np.float32, copy=False)
    else:
        fp = np.asarray(fps, dtype=np.float32)
        if fp.ndim == 1:
            fp = fp.reshape(1, -1)
    sg_scores = fp @ sg_weight
    og_scores = fp @ og_weight
    diff = sg_scores - og_scores
    total = sg_scores + og_scores
    synergy_score_array = np.zeros_like(diff, dtype=np.float32)
    np.divide(diff, total, out=synergy_score_array, where=total > 0)
    return synergy_score_array
