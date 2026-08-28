from typing import Dict, FrozenSet, List, Set, Tuple
from rdkit import Chem
from utils.ga_utils.fragment import get_core_structure

def map_user_scaffold_to_molecule(mol: Chem.Mol, user_scaffold: str) -> FrozenSet[int]:
    user_mol = Chem.MolFromSmiles(get_core_structure(user_scaffold))
    matches = mol.GetSubstructMatches(user_mol) if user_mol is not None else ()
    return frozenset(matches[0]) if matches else frozenset()

def get_brics_fragments_atom_indices(
    mol: Chem.Mol,
    fragment_smiles_list: List[str],
) -> Dict[str, List[FrozenSet[int]]]:
    return {
        frag: [
            frozenset(match)
            for match in mol.GetSubstructMatches(Chem.MolFromSmiles(get_core_structure(frag)))
        ]
        for frag in fragment_smiles_list
    }

def identify_protected_brics_fragments(
    mol: Chem.Mol,
    fragment_smiles_list: List[str],
    user_scaffold_atoms: FrozenSet[int],
    overlap_threshold: float = 0.0,
) -> Tuple[Set[str], Dict[str, FrozenSet[int]]]:
    protected: Set[str] = set()
    fragment_to_atoms: Dict[str, FrozenSet[int]] = {}

    for frag, matches in get_brics_fragments_atom_indices(mol, fragment_smiles_list).items():
        if not matches:
            continue
        best_match = max(matches, key=lambda atoms: len(atoms & user_scaffold_atoms))
        overlap = len(best_match & user_scaffold_atoms)
        fragment_to_atoms[frag] = best_match
        if overlap and overlap / len(best_match) > overlap_threshold:
            protected.add(frag)

    return protected, fragment_to_atoms

def find_overlapping_fragments(
    mol: Chem.Mol,
    fragment_scores: List[dict],
    user_scaffold: str,
) -> Tuple[List[dict], int]:
    user_atoms = map_user_scaffold_to_molecule(mol, user_scaffold)
    candidates = []
    excluded_count = 0

    for item in fragment_scores:
        frag_atoms = item.get("atom_indices")
        overlaps = bool(frag_atoms & user_atoms) if frag_atoms else fragment_overlaps(mol, item["fragment"], user_atoms)

        if overlaps:
            excluded_count += 1
        else:
            candidates.append(item)

    return candidates, excluded_count

def find_overlapping_fragments_by_atoms(
    user_atoms: FrozenSet[int],
    fragment_scores: List[dict],
) -> Tuple[List[dict], int]:
    candidates = [
        item for item in fragment_scores
        if not item["atom_indices"] & user_atoms
    ]
    return candidates, len(fragment_scores) - len(candidates)

def get_protected_fragment_count(
    mol: Chem.Mol,
    user_scaffold: str,
    all_brics_fragments: List[str],
) -> int:
    user_atoms = map_user_scaffold_to_molecule(mol, user_scaffold)
    protected, _ = identify_protected_brics_fragments(mol, all_brics_fragments, user_atoms)
    return len(protected)

def fragment_overlaps(mol: Chem.Mol, frag_smiles: str, user_atoms: FrozenSet[int]) -> bool:
    frag_mol = Chem.MolFromSmiles(get_core_structure(frag_smiles))
    return any(set(match) & user_atoms for match in mol.GetSubstructMatches(frag_mol))
