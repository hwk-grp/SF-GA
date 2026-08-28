import os
import sys
from typing import Dict, List, Optional, Tuple

from rdkit import Chem

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


class PgpScorer:

    def __init__(self, target: str = "nonsubs") -> None:
        self.target = target
        self.cache: Dict[str, float] = {}
        self.scored: List[Tuple[int, str, float]] = []

    @staticmethod
    def canonicalize(smiles: Optional[str]) -> Optional[str]:
        if not smiles or not smiles.strip():
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(mol, canonical=True)

    def score_list(self, smiles_list: List[str]) -> List[float]:
        canon = [self.canonicalize(smi) for smi in smiles_list]

        todo: List[str] = []
        seen_this_batch: set = set()
        for canonical in canon:
            if canonical is None or canonical in self.cache or canonical in seen_this_batch:
                continue
            seen_this_batch.add(canonical)
            todo.append(canonical)

        if todo:
            from utils.ensemble_predictor import predict

            for canonical, prob in zip(todo, predict(todo, target=self.target)):
                score = float(prob)
                self.cache[canonical] = score
                self.scored.append((len(self.scored) + 1, canonical, score))

        return [0.0 if canonical is None else self.cache[canonical] for canonical in canon]
