import random
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from rdkit import Chem
from utils.ga_utils.fragment import *
from utils.ga_utils.synergy import *
from utils.ga_utils.target_scaffold import *

class MutationError(RuntimeError):
    pass

DEFAULT_THRESHOLD_K = 1.0


def resolve_threshold(scores: np.ndarray, k: Optional[float], direction: int) -> float:
    if k is None:
        return 0.0
    return float(scores.mean() + direction * float(k) * scores.std())


def threshold_ladder(k: Optional[float]) -> List[Optional[float]]:
    if k is None:
        return [None]

    start = float(k)
    if start < 0:
        return [start, None]

    steps: List[Optional[float]] = []
    step = start
    while step > 0:
        steps.append(step)
        step -= 1.0
    steps.append(0.0)
    steps.append(None)
    return steps


def discard_fragment(smiles: str, sg_data: np.ndarray, og_data: np.ndarray, user_scaffold: Optional[str] = None,
                     rng=random, threshold_k: Optional[float] = DEFAULT_THRESHOLD_K):
    mol = Chem.MolFromSmiles(smiles)
    frag_info = decompose_fragment(smiles)

    fragments_with_atoms = [(info["smiles"], info["original_atoms"]) for info in frag_info]
    fps = [mol_to_fp(smi) for smi, _ in fragments_with_atoms]
    fps = [v for v in fps if v is not None and len(v) > 0]
    if not fps:
        return None
    total_fps = np.stack(fps).sum(axis=0)

    fragment_scores = []
    for idx, (frag_smi, atom_indices) in enumerate(fragments_with_atoms):
        frag_vec = mol_to_fp(frag_smi)
        if frag_vec is None or len(frag_vec) == 0:
            continue
        remained = total_fps - frag_vec

        sg_w, og_w = compute_synergy_weight_vectors(remained, sg_data, og_data)
        score_arr = synergy_scoring([frag_vec], sg_w, og_w)
        score = float(score_arr[0])

        fragment_scores.append({
            "fragment": frag_smi,
            "atom_indices": atom_indices,
            "synergy_score": score,
            "frag_idx": int(idx),
        })

    seen = set()
    deduped = []
    for item in fragment_scores:
        key = item["atom_indices"] if isinstance(item["atom_indices"], frozenset) else frozenset(item["atom_indices"])
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    fragment_scores = deduped

    clean_frag = []
    for item in fragment_scores:
        core = get_core_structure(item["fragment"])
        new_item = dict(item)
        new_item["core_pattern"] = core
        clean_frag.append(new_item)

    if user_scaffold:
        discard_candidates, _excluded_count = find_overlapping_fragments(
            mol,
            clean_frag,
            user_scaffold,
        )
    else:
        discard_candidates = clean_frag

    if not discard_candidates:
        return None

    score_list = [float(item["synergy_score"]) for item in discard_candidates]
    score_arr = np.asarray(score_list, dtype=np.float32)
    neg_indices = np.flatnonzero(score_arr < 0.0)
    if len(neg_indices) != 0:
        discard_candidates = [discard_candidates[i] for i in neg_indices]
        score_arr = score_arr[neg_indices]
        weights = None
        for step in threshold_ladder(threshold_k):
            threshold = resolve_threshold(score_arr, step, -1)
            step_weights = [abs(min(s, 0.0)) if s <= threshold else 0.0 for s in score_arr]
            if sum(step_weights) > 0:
                weights = step_weights
                break
        if weights is None:
            weights = [abs(min(s, 0.0)) for s in score_arr]
    else:
        weights = [1.0 - s for s in score_arr]

    weights_arr = np.asarray(weights, dtype=np.float64)
    if (
        len(weights_arr) != len(discard_candidates)
        or not np.isfinite(weights_arr).all()
        or np.any(weights_arr < 0)
        or float(weights_arr.sum()) <= 0.0
    ):
        weights = [1.0] * len(discard_candidates)
    else:
        weights = weights_arr.tolist()

    indices = list(range(len(discard_candidates)))
    sel = rng.choices(indices, weights=weights, k=1)[0]
    discarded = discard_candidates[sel]["fragment"]
    score = discard_candidates[sel]["synergy_score"]
    frag_idx = int(discard_candidates[sel].get("frag_idx"))

    discard_vec = total_fps - mol_to_fp(discarded)
    sg_weight_vec, og_weight_vec = compute_synergy_weight_vectors(discard_vec, sg_data, og_data)
    return discarded, score, sg_weight_vec, og_weight_vec, frag_idx

def compute_fragment_environment_weights(
        smiles: str,
        fragment: str,
        sg_data: np.ndarray,
        og_data: np.ndarray,
):
    frag_info = decompose_fragment(smiles)
    fragments_with_atoms = [(info["smiles"], info["original_atoms"]) for info in frag_info] if frag_info else []
    fps = [mol_to_fp(frag_smi) for frag_smi, _ in fragments_with_atoms]
    fps = [v for v in fps if v is not None and len(v) > 0]

    total_fps = np.stack(fps).sum(axis=0)
    remained_vec = total_fps - mol_to_fp(fragment)
    return compute_synergy_weight_vectors(
        remained_vec,
        sg_data,
        og_data,
    )

def get_replacement_candidates(smiles: str, fragment: str) -> pd.DataFrame:
    frag_type = fragment_classifier(fragment)
    attach_pts = get_attachment_points(smiles, fragment)
    frag_list = get_candidate_fragments(frag_type, attach_pts)
    discard_can = get_canonical_fragment(fragment)
    if discard_can and not frag_list.empty:
        keep = (frag_list["canonical"] != discard_can).to_numpy()
        vec_matrix = get_vec_matrix(frag_list)
        frag_list = frag_list[keep].reset_index(drop=True)
        if vec_matrix is not None:
            attach_vec_matrix(frag_list, vec_matrix[keep])
    return frag_list

def score_replacement_candidates(frag_list: pd.DataFrame, sg_weight_vec, og_weight_vec) -> np.ndarray:
    if frag_list.empty:
        return np.array([], dtype=np.float32)
    vecs = get_vec_matrix(frag_list)
    if vecs is None:
        vecs = np.asarray([mol_to_fp(smi) for smi in frag_list["smiles"]], dtype=np.float32)
    scores = synergy_scoring(vecs, sg_weight_vec, og_weight_vec)
    return np.asarray(scores, dtype=np.float32)

def select_replacement(frag_list: pd.DataFrame, scores_list, rng=random,
                       threshold_k: Optional[float] = DEFAULT_THRESHOLD_K) -> Optional[Tuple[str, float]]:
    if frag_list is None or frag_list.empty or len(scores_list) == 0:
        return None
    if len(scores_list) != len(frag_list):
        return None
    scores_arr = np.asarray(scores_list, dtype=np.float32)
    pos_indices = np.flatnonzero(scores_arr > 0.0)
    if len(pos_indices) != 0:
        frag_list = frag_list.iloc[pos_indices].reset_index(drop=True)
        scores_arr = scores_arr[pos_indices]
        if len(frag_list) == 0:
            return None
        weights = None
        for step in threshold_ladder(threshold_k):
            threshold = resolve_threshold(scores_arr, step, +1)
            step_weights = np.where(scores_arr >= threshold, scores_arr, 0.0)
            if float(step_weights.sum()) > 0:
                weights = step_weights
                break
        if weights is None:
            weights = 1.0 + scores_arr
    else:
        weights = 1.0 + scores_arr

    indices = list(range(len(frag_list)))
    if not indices or len(weights) != len(indices):
        return None
    if float(np.sum(weights)) <= 0:
        weights = [1.0] * len(indices)

    sel = rng.choices(indices, weights=weights, k=1)[0]
    replacement = frag_list.iloc[sel]["smiles"]
    score = float(scores_arr[sel])

    return replacement, score

def mutate_fragment(smiles: str, fragment: str, sg_weight_vec, og_weight_vec, rng=random,
                    threshold_k: Optional[float] = DEFAULT_THRESHOLD_K) -> Optional[Tuple[str, float]]:
    frag_list = get_replacement_candidates(smiles, fragment)
    if frag_list.empty:
        return None
    scores_list = score_replacement_candidates(frag_list, sg_weight_vec, og_weight_vec)
    return select_replacement(frag_list, scores_list, rng=rng, threshold_k=threshold_k)
