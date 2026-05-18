from typing import Optional, Tuple
import numpy as np
from utils.ga_utils.fragment import rebuild_fragment
from utils.ga_utils.mutation import discard_fragment, mutate_fragment

def mutate_peripheral_fragment(
    smiles: str,
    sg_data: np.ndarray,
    og_data: np.ndarray,
    user_scaffold: Optional[str],
) -> Tuple[str, float, str, float, str]:

    out = discard_fragment(
        smiles,
        sg_data,
        og_data,
        user_scaffold=user_scaffold,
    )

    discarded, discard_score, sg_weight_vec, og_weight_vec, frag_idx = out
    replacement_out = mutate_fragment(
        smiles,
        discarded,
        sg_weight_vec,
        og_weight_vec,
    )

    replacement, replace_score = replacement_out
    mutated_smiles = rebuild_fragment(smiles, discarded, replacement, remove_idx=frag_idx)

    return (
        discarded,
        discard_score,
        replacement,
        replace_score,
        mutated_smiles,
    )
