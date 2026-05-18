import random
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from rdkit import Chem
from utils.ga_utils.fragment import *
from utils.ga_utils.synergy import *
from utils.ga_utils.scaffold import *

class MutationError(RuntimeError):
    pass

def discard_fragment(smiles: str, sg_data: np.ndarray, og_data: np.ndarray, user_scaffold: Optional[str] = None):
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
        discard_candidates = find_overlapping_fragments(mol, clean_frag, user_scaffold)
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
        threshold = float(score_arr.mean() - score_arr.std())
        weights = [abs(min(s, 0.0)) if s <= threshold else 0.0 for s in score_arr]
        if sum(weights) == 0:
            weights = [abs(min(s, 0.0)) for s in score_arr]
    else:
        weights = [1.0 - s for s in score_arr]

    indices = list(range(len(discard_candidates)))
    sel = random.choices(indices, weights=weights, k=1)[0]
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
        frag_list = frag_list[
            frag_list["smiles"].apply(get_canonical_fragment) != discard_can
        ].reset_index(drop=True)
    return frag_list

def score_replacement_candidates(frag_list: pd.DataFrame, sg_weight_vec, og_weight_vec) -> List[float]:
    if frag_list.empty:
        return []
    vecs = frag_list["vec"].tolist()
    scores = synergy_scoring(vecs, sg_weight_vec, og_weight_vec)
    scores_arr = np.asarray(scores, dtype=np.float32)
    return scores_arr.tolist()

def select_replacement(frag_list: pd.DataFrame, scores_list: List[float]) -> Optional[Tuple[str, float]]:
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
        threshold = float(scores_arr.mean() + scores_arr.std())
        weights = [float(s) if s >= threshold else 0.0 for s in scores_arr]

        if sum(weights) == 0:
            weights = [1.0 + s for s in scores_arr]
    else:
        weights = [1.0 + s for s in scores_arr]

    indices = list(range(len(frag_list)))
    if not indices or len(weights) != len(indices):
        return None
    if sum(weights) <= 0:
        weights = [1.0] * len(indices)

    sel = random.choices(indices, weights=weights, k=1)[0]
    replacement = frag_list.iloc[sel]["smiles"]
    score = float(scores_arr[sel])

    return replacement, score

def mutate_fragment(smiles: str, fragment: str, sg_weight_vec, og_weight_vec) -> Optional[Tuple[str, float]]:
    frag_list = get_replacement_candidates(smiles, fragment)
    if frag_list.empty:
        return None
    scores_list = score_replacement_candidates(frag_list, sg_weight_vec, og_weight_vec)
    return select_replacement(frag_list, scores_list)
