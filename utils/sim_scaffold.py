import random
from functools import lru_cache
from typing import FrozenSet, List, Optional, Sequence

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Scaffolds import MurckoScaffold

from utils.ga_utils.fragment import (
    decompose_fragment,
    get_core_structure,
    rebuild_fragment,
)
from utils.ga_utils.mutation import (
    DEFAULT_THRESHOLD_K,
    get_replacement_candidates,
    resolve_threshold,
    score_replacement_candidates,
    threshold_ladder,
)
from utils.ga_utils.synergy import (
    compute_synergy_weight_vectors,
    mol_to_fp,
    synergy_scoring,
)

DEFAULT_MIN_ORIGIN_SIMILARITY = 0.5
MAX_ATTEMPTS = 10
MAX_REBUILD_TRIALS = 25

ECFP4_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=50000)
def safe_core_structure(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    return get_core_structure(smiles)


@lru_cache(maxsize=50000)
def ecfp4_fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return ECFP4_GENERATOR.GetFingerprint(mol) if mol is not None else None


def ecfp4_similarity(smiles_a: str, smiles_b: str) -> float:
    fp_a = ecfp4_fingerprint(smiles_a)
    fp_b = ecfp4_fingerprint(smiles_b)
    if fp_a is None or fp_b is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


@lru_cache(maxsize=100000)
def mcs_difference(core_a: str, core_b: str) -> float:
    mol_a = Chem.MolFromSmiles(core_a) if core_a else None
    mol_b = Chem.MolFromSmiles(core_b) if core_b else None
    if mol_a is None or mol_b is None:
        return 0.0

    larger = max(mol_a.GetNumAtoms(), mol_b.GetNumAtoms())
    if larger == 0:
        return 0.0
    mcs = rdFMCS.FindMCS([mol_a, mol_b], timeout=2)
    shared = int(mcs.numAtoms)
    return float(min(max(1.0 - (shared / larger), 0.0), 1.0))


def mcs_difference_weights(discarded: str, replacements: Sequence[str]) -> np.ndarray:
    n = len(replacements)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    discard_core = safe_core_structure(discarded)
    diffs = np.zeros(n, dtype=np.float64)
    if discard_core:
        for i, replacement in enumerate(replacements):
            core = safe_core_structure(replacement)
            if core:
                diffs[i] = mcs_difference(discard_core, core)

    if not np.isfinite(diffs).all():
        return np.full(n, 1.0 / n, dtype=np.float64)

    low, high = float(diffs.min()), float(diffs.max())
    scaled = np.zeros(n, dtype=np.float64) if high <= low else (diffs - low) / (high - low)
    weights = 1.0 - scaled

    total = float(weights.sum())
    if total <= 0.0:
        return np.full(n, 1.0 / n, dtype=np.float64)
    return weights / total


@lru_cache(maxsize=50000)
def murcko_scaffold(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return None
    return Chem.MolToSmiles(scaffold, canonical=True)


def scaffold_atom_matches(mol: Chem.Mol, scaffold_smiles: str) -> List[FrozenSet[int]]:
    scaffold_core = safe_core_structure(scaffold_smiles)
    scaffold_mol = Chem.MolFromSmiles(scaffold_core) if scaffold_core else None
    if scaffold_mol is None:
        return []
    return [frozenset(match) for match in mol.GetSubstructMatches(scaffold_mol)]


def fragment_overlaps_core(
    fragment_atoms: FrozenSet[int],
    core_matches: List[FrozenSet[int]],
) -> bool:
    if not fragment_atoms:
        return False
    return any(fragment_atoms & core_atoms for core_atoms in core_matches)


def select_discard_candidate(discard_candidates: List[dict], rng=random,
                              threshold_k: Optional[float] = DEFAULT_THRESHOLD_K) -> dict:
    score_arr = np.asarray(
        [float(item["synergy_score"]) for item in discard_candidates],
        dtype=np.float32,
    )
    neg_indices = np.flatnonzero(score_arr < 0.0)
    if len(neg_indices) != 0:
        discard_candidates = [discard_candidates[i] for i in neg_indices]
        score_arr = score_arr[neg_indices]
        weights = None
        for step in threshold_ladder(threshold_k):
            threshold = resolve_threshold(score_arr, step, -1)
            step_weights = [abs(min(float(s), 0.0)) if s <= threshold else 0.0 for s in score_arr]
            if sum(step_weights) > 0:
                weights = step_weights
                break
        if weights is None:
            weights = [abs(min(float(s), 0.0)) for s in score_arr]
    else:
        weights = [max(1.0 - float(s), 0.0) for s in score_arr]

    if sum(weights) == 0:
        weights = [1.0] * len(discard_candidates)

    selected = rng.choices(range(len(discard_candidates)), weights=weights, k=1)[0]
    return discard_candidates[selected]


def resolve_scaffold_fragment(
    smiles: str,
    sg_data: np.ndarray,
    og_data: np.ndarray,
    scaffold: Optional[str] = None,
    rng=random,
    threshold_k: Optional[float] = DEFAULT_THRESHOLD_K,
):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    core = scaffold or murcko_scaffold(smiles)
    if not core:
        return None
    core_matches = scaffold_atom_matches(mol, core)
    if not core_matches:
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
        if not fragment_overlaps_core(atom_indices, core_matches):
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

    selected = select_discard_candidate(discard_candidates, rng=rng, threshold_k=threshold_k)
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


def positive_synergy_indices(scores) -> np.ndarray:
    scores_arr = np.asarray(scores, dtype=np.float32)
    if scores_arr.size == 0:
        return np.zeros(0, dtype=int)
    return np.flatnonzero(scores_arr > 0.0)


def weighted_draw_order(weights: np.ndarray, rng=random, limit: int = MAX_REBUILD_TRIALS) -> List[int]:
    remaining = list(range(len(weights)))
    pool = [float(w) for w in weights]
    order: List[int] = []
    while remaining and len(order) < limit:
        if sum(pool) <= 0.0:
            pool = [1.0] * len(remaining)
        selected = rng.choices(range(len(remaining)), weights=pool, k=1)[0]
        order.append(remaining.pop(selected))
        pool.pop(selected)
    return order


def attempt_scaffold_mutation(
    smiles: str,
    sg_data: np.ndarray,
    og_data: np.ndarray,
    scaffold: Optional[str] = None,
    rng=random,
    threshold_k: Optional[float] = DEFAULT_THRESHOLD_K,
) -> Optional[dict]:
    resolved = resolve_scaffold_fragment(
        smiles,
        sg_data,
        og_data,
        scaffold=scaffold,
        rng=rng,
        threshold_k=threshold_k,
    )
    if resolved is None:
        return None

    discarded, discard_score, sg_weight_vec, og_weight_vec, frag_idx = resolved
    frag_list = get_replacement_candidates(smiles, discarded)
    if frag_list.empty:
        return None

    scores = score_replacement_candidates(frag_list, sg_weight_vec, og_weight_vec)
    keep_indices = positive_synergy_indices(scores)
    if keep_indices.size == 0:
        return None

    replacements = [str(frag_list.iloc[int(i)]["smiles"]) for i in keep_indices]
    weights = mcs_difference_weights(discarded, replacements)

    for position in weighted_draw_order(weights, rng=rng):
        replacement = replacements[position]
        mutated_smiles = rebuild_fragment(
            smiles,
            discarded,
            replacement,
            remove_idx=frag_idx,
        )
        if not mutated_smiles:
            continue
        return {
            "discarded": discarded,
            "discard_score": float(discard_score),
            "replacement": replacement,
            "replace_score": float(scores[int(keep_indices[position])]),
            "mutated_smiles": mutated_smiles,
        }
    return None


def mutate_scaffold_fragment(
    smiles: str,
    sg_data: np.ndarray,
    og_data: np.ndarray,
    scaffold: Optional[str] = None,
    origin_smiles: Optional[str] = None,
    min_origin_similarity: float = DEFAULT_MIN_ORIGIN_SIMILARITY,
    rng=random,
    threshold_k: Optional[float] = DEFAULT_THRESHOLD_K,
) -> Optional[dict]:
    reference = origin_smiles or smiles
    parent_core = murcko_scaffold(smiles)
    threshold = float(min_origin_similarity)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        out = attempt_scaffold_mutation(
            smiles,
            sg_data,
            og_data,
            scaffold=scaffold,
            rng=rng,
            threshold_k=threshold_k,
        )
        if out is None:
            continue

        if murcko_scaffold(out["mutated_smiles"]) == parent_core:
            continue

        similarity = ecfp4_similarity(out["mutated_smiles"], reference)
        if similarity >= threshold:
            out["origin_similarity"] = similarity
            out["origin_smiles"] = reference
            out["attempts"] = attempt
            return out

    return None
