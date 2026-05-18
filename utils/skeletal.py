import random
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold

from utils.ga_utils.fragment import (
    decompose_fragment,
    get_core_structure,
    rebuild_fragment,
)
from utils.ga_utils.mutation import (
    get_replacement_candidates,
    score_replacement_candidates,
    select_replacement,
)
from utils.ga_utils.synergy import (
    compute_synergy_weight_vectors,
    mol_to_fp,
    synergy_scoring,
)


def _murcko_smiles(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return ""
    return Chem.MolToSmiles(scaffold, canonical=True)


def _safe_core_structure(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    return get_core_structure(smiles)


def _maccs_similarity(smiles_a: str, smiles_b: str) -> float:
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return 0.0
    fp_a = MACCSkeys.GenMACCSKeys(mol_a)
    fp_b = MACCSkeys.GenMACCSKeys(mol_b)
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def _manipulated_counts(smiles_a: str, smiles_b: str) -> Tuple[int, int]:
    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)
    if mol_a is None or mol_b is None:
        return 10**9, 10**9

    mcs = rdFMCS.FindMCS([mol_a, mol_b], timeout=2)
    atom_diff = max(mol_a.GetNumAtoms(), mol_b.GetNumAtoms()) - int(mcs.numAtoms)
    bond_diff = max(mol_a.GetNumBonds(), mol_b.GetNumBonds()) - int(mcs.numBonds)
    return atom_diff, bond_diff


def _passes_skeletal_filter(
    remove: str,
    replace: str,
    filters: Optional[Dict[str, float]] = None,
) -> bool:
    filters = dict(filters or {})
    remove_core = _safe_core_structure(remove)
    replace_core = _safe_core_structure(replace)
    if not remove_core or not replace_core:
        return False

    atom_diff, bond_diff = _manipulated_counts(remove_core, replace_core)
    similarity = _maccs_similarity(remove_core, replace_core)

    return (
        atom_diff <= int(filters.get("max_manipulated_atoms", 2))
        or bond_diff <= int(filters.get("max_manipulated_bonds", 2))
        or atom_diff + bond_diff <= int(filters.get("max_manipulated_total", 3))
        or similarity >= float(filters.get("min_maccs_similarity", 0.7))
    )


def _scaffold_atom_matches(mol: Chem.Mol, scaffold_smiles: str) -> List[FrozenSet[int]]:
    scaffold_core = _safe_core_structure(scaffold_smiles)
    scaffold_mol = Chem.MolFromSmiles(scaffold_core) if scaffold_core else None
    if scaffold_mol is None:
        return []
    return [frozenset(match) for match in mol.GetSubstructMatches(scaffold_mol)]


def _is_fragment_inside_scaffold(
    fragment_atoms: FrozenSet[int],
    scaffold_matches: List[FrozenSet[int]],
) -> bool:
    if not fragment_atoms:
        return False
    return any(fragment_atoms <= scaffold_atoms for scaffold_atoms in scaffold_matches)


def _select_discard_candidate(discard_candidates: List[dict]) -> dict:
    score_arr = np.asarray(
        [float(item["synergy_score"]) for item in discard_candidates],
        dtype=np.float32,
    )
    neg_indices = np.flatnonzero(score_arr < 0.0)
    if len(neg_indices) != 0:
        discard_candidates = [discard_candidates[i] for i in neg_indices]
        score_arr = score_arr[neg_indices]
        threshold = float(score_arr.mean() - score_arr.std())
        weights = [abs(min(float(s), 0.0)) if s <= threshold else 0.0 for s in score_arr]
        if sum(weights) == 0:
            weights = [abs(min(float(s), 0.0)) for s in score_arr]
    else:
        weights = [max(1.0 - float(s), 0.0) for s in score_arr]

    if sum(weights) == 0:
        weights = [1.0] * len(discard_candidates)

    selected = random.choices(range(len(discard_candidates)), weights=weights, k=1)[0]
    return discard_candidates[selected]


def resolve_skeletal_fragment(
    smiles: str,
    sg_data: np.ndarray,
    og_data: np.ndarray,
    scaffold: Optional[str],
):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not scaffold:
        return None

    scaffold_matches = _scaffold_atom_matches(mol, scaffold)
    if not scaffold_matches:
        return None

    frag_info = decompose_fragment(smiles)
    fragments_with_atoms = [
        (info["smiles"], info["original_atoms"], int(idx))
        for idx, info in enumerate(frag_info)
    ]
    fps = [mol_to_fp(frag_smi) for frag_smi, _atoms, _idx in fragments_with_atoms]
    fps = [fp for fp in fps if fp is not None and len(fp) > 0]
    if not fps:
        return None
    total_fps = np.stack(fps).sum(axis=0)

    fragment_scores = []
    for frag_smi, atom_indices, frag_idx in fragments_with_atoms:
        if not _is_fragment_inside_scaffold(atom_indices, scaffold_matches):
            continue

        frag_vec = mol_to_fp(frag_smi)
        if frag_vec is None or len(frag_vec) == 0:
            continue

        remained = total_fps - frag_vec
        sg_weight_vec, og_weight_vec = compute_synergy_weight_vectors(
            remained,
            sg_data,
            og_data,
        )
        score = float(synergy_scoring([frag_vec], sg_weight_vec, og_weight_vec)[0])
        fragment_scores.append({
            "fragment": frag_smi,
            "atom_indices": atom_indices,
            "synergy_score": score,
            "frag_idx": frag_idx,
        })

    seen_atoms = set()
    discard_candidates = []
    for item in fragment_scores:
        atom_key = item["atom_indices"]
        if atom_key in seen_atoms:
            continue
        seen_atoms.add(atom_key)
        discard_candidates.append(item)

    if not discard_candidates:
        return None

    selected = _select_discard_candidate(discard_candidates)
    discarded = selected["fragment"]
    discard_vec = total_fps - mol_to_fp(discarded)
    sg_weight_vec, og_weight_vec = compute_synergy_weight_vectors(
        discard_vec,
        sg_data,
        og_data,
    )
    return (
        discarded,
        float(selected["synergy_score"]),
        sg_weight_vec,
        og_weight_vec,
        int(selected["frag_idx"]),
    )


def filter_skeletal_candidates(
    smiles: str,
    discarded: str,
    frag_idx: int,
    frag_list: pd.DataFrame,
    skeletal_filters: Optional[Dict[str, float]] = None,
) -> Tuple[List[Tuple[str, str, int]], pd.DataFrame]:
    allowed_rows: List[Tuple[str, str, int]] = []
    origin_scaffold = _murcko_smiles(smiles)
    for row_idx, row in frag_list.iterrows():
        replacement = row["smiles"]
        if not _passes_skeletal_filter(discarded, replacement, skeletal_filters):
            continue
        mutated_smiles = rebuild_fragment(
            smiles,
            discarded,
            replacement,
            remove_idx=frag_idx,
        )
        if not mutated_smiles:
            continue
        if _murcko_smiles(mutated_smiles) == origin_scaffold:
            continue
        allowed_rows.append((replacement, mutated_smiles, int(row_idx)))

    if not allowed_rows:
        return [], frag_list.iloc[0:0].copy()

    allowed_frag_list = frag_list.iloc[
        [row_idx for _replacement, _mutated_smiles, row_idx in allowed_rows]
    ].reset_index(drop=True)
    return allowed_rows, allowed_frag_list


def mutate_skeletal_fragment(
    smiles: str,
    sg_data: np.ndarray,
    og_data: np.ndarray,
    scaffold: Optional[str],
    skeletal_filters: Optional[Dict[str, float]] = None,
) -> Optional[Tuple[str, float, str, float, str]]:
    resolved = resolve_skeletal_fragment(
        smiles,
        sg_data,
        og_data,
        scaffold,
    )
    if resolved is None:
        return None

    discarded, discard_score, sg_weight_vec, og_weight_vec, frag_idx = resolved
    frag_list = get_replacement_candidates(smiles, discarded)
    if frag_list.empty:
        return None

    allowed_rows, allowed_frag_list = filter_skeletal_candidates(
        smiles,
        discarded,
        frag_idx,
        frag_list,
        skeletal_filters=skeletal_filters,
    )
    if allowed_frag_list.empty:
        return None

    scores_list = score_replacement_candidates(
        allowed_frag_list,
        sg_weight_vec,
        og_weight_vec,
    )
    replacement, replace_score = select_replacement(allowed_frag_list, scores_list)
    mutated_smiles = next(
        mutated
        for candidate, mutated, _row_idx in allowed_rows
        if candidate == replacement
    )

    return (
        discarded,
        discard_score,
        replacement,
        replace_score,
        mutated_smiles,
    )
