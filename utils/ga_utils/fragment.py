import os
import re
from typing import Dict, FrozenSet, List, Optional, Tuple
import pandas as pd
from rdkit import Chem
from rdkit.Chem import BRICS
from utils.ga_utils.synergy import mol_to_fp

BRICS_COMPATIBILITY = {
    1:  {3, 5, 10},
    3:  {1, 4, 13, 14, 15, 16},
    4:  {3, 5, 11},
    5:  {1, 4, 12, 13, 14, 15, 16},
    6:  {13, 14, 15, 16},
    7:  {7},
    8:  {9, 10, 13, 14, 15, 16},
    9:  {8, 13, 14, 15, 16},
    10: {1, 8, 13, 14, 15, 16},
    11: {4, 13, 14, 15, 16},
    12: {5},
    13: {3, 5, 6, 8, 9, 10, 11, 14, 15, 16},
    14: {3, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16},
    15: {3, 5, 6, 8, 9, 10, 11, 13, 14, 16},
    16: {3, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16},
}

def _are_compatible(brics_type1, brics_type2) -> bool:
    return brics_type2 in BRICS_COMPATIBILITY.get(brics_type1, set())

def _canonical_without_atommap(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _mol_to_smiles_without_atommap(mol, canonical=True)

def _mol_to_smiles_without_atommap(mol: Chem.Mol, canonical: bool = True) -> str:
    out = Chem.Mol(mol)
    for atom in out.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(out, canonical=canonical)

def _fragment_smiles_without_atommap(mol: Chem.Mol) -> str:
    return re.sub(r":\d+(?=\])", "", Chem.MolToSmiles(mol, canonical=True))

def _break_brics_bonds_with_ids(mol: Chem.Mol) -> Chem.Mol:
    rw = Chem.RWMol(mol)

    for bond_id, ((a1, a2), (l1, l2)) in enumerate(BRICS.FindBRICSBonds(mol), start=1):
        a1, a2 = int(a1), int(a2)
        iso1, iso2 = int(float(l1)), int(float(l2))

        orig_bond = rw.GetBondBetweenAtoms(a1, a2)
        if orig_bond is None:
            continue
        bt = orig_bond.GetBondType()

        for atom_idx, iso in [(a1, iso1), (a2, iso2)]:
            d = Chem.Atom(0)
            d.SetIsotope(iso)
            d.SetAtomMapNum(bond_id)
            d_idx = rw.AddAtom(d)
            rw.AddBond(atom_idx, d_idx, bt)
        rw.RemoveBond(a1, a2)

    return rw.GetMol()


def _dummy_atoms_with_bond_id(mol: Chem.Mol) -> List[Tuple[int, int, int, int]]:
    result = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        neighbors = atom.GetNeighbors()
        if not neighbors:
            continue
        result.append((
            atom.GetIdx(),
            int(atom.GetAtomMapNum() or 0),
            int(atom.GetIsotope() or 0),
            neighbors[0].GetIdx(),
        ))
    return result

def _decompose_with_bond_ids(origin_smiles: str) -> List[dict]:
    mol = Chem.MolFromSmiles(origin_smiles)
    broken = _break_brics_bonds_with_ids(mol)
    frags = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=True)

    frag_info = []
    for f in frags:
        smi = _fragment_smiles_without_atommap(f)
        frag_info.append({
            "mol": f,
            "smiles": smi or "",
            "canonical_nomap": _canonical_without_atommap(smi) if smi else None,
        })

    return frag_info

def decompose_fragment(smiles: str) -> List[dict]:
    mol = Chem.MolFromSmiles(smiles)
    original_atom_count = mol.GetNumAtoms()
    broken = _break_brics_bonds_with_ids(mol)

    frag_atom_indices = Chem.GetMolFrags(broken, asMols=False, sanitizeFrags=False)
    frag_mols = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=True)

    frag_info: List[dict] = []
    for f, atom_indices in zip(frag_mols, frag_atom_indices):
        smi = _fragment_smiles_without_atommap(f)
        original_atoms: FrozenSet[int] = frozenset(i for i in atom_indices if i < original_atom_count)
        frag_info.append({
            "mol": f,
            "smiles": smi,
            "canonical_nomap": _canonical_without_atommap(smi) if smi else None,
            "original_atoms": original_atoms,
        })
    return frag_info

def _join_on_bond_id(mol_a: Chem.Mol, mol_b: Chem.Mol, bond_id: int) -> Optional[Chem.Mol]:
    bond_id = int(bond_id)
    a_dummies = [(idx, nb) for idx, bid, _iso, nb in _dummy_atoms_with_bond_id(mol_a) if bid == bond_id]
    b_dummies = [(idx, nb) for idx, bid, _iso, nb in _dummy_atoms_with_bond_id(mol_b) if bid == bond_id]
    if not a_dummies or not b_dummies:
        return None

    a_dummy_idx, a_neighbor = a_dummies[0]
    b_dummy_idx, b_neighbor = b_dummies[0]

    combined = Chem.CombineMols(mol_a, mol_b)
    rw = Chem.RWMol(combined)
    offset = mol_a.GetNumAtoms()

    rw.AddBond(int(a_neighbor), int(b_neighbor + offset), Chem.BondType.SINGLE)
    for idx in sorted([int(a_dummy_idx), int(b_dummy_idx + offset)], reverse=True):
        rw.RemoveAtom(idx)

    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out

def _assign_bond_ids_to_replacement(rep: Chem.Mol, required: List[Tuple[int, int]]) -> Optional[Chem.Mol]:
    rep_dummies = [
        (a.GetIdx(), int(a.GetIsotope() or 0))
        for a in rep.GetAtoms()
        if a.GetAtomicNum() == 0
    ]
    if len(rep_dummies) < len(required):
        return None

    required_sorted = sorted([(int(bid), int(piso)) for bid, piso in required])
    used: set = set()
    assignment: Dict[int, int] = {}

    def backtrack(i: int) -> bool:
        if i >= len(required_sorted):
            return True
        bid, partner_iso = required_sorted[i]
        for dummy_idx, dummy_iso in rep_dummies:
            if dummy_idx in used:
                continue
            if not _are_compatible(dummy_iso, partner_iso):
                continue
            used.add(dummy_idx)
            assignment[bid] = dummy_idx
            if backtrack(i + 1):
                return True
            used.discard(dummy_idx)
            assignment.pop(bid, None)
        return False

    if not backtrack(0):
        return None

    rw = Chem.RWMol(rep)
    for bid, dummy_idx in assignment.items():
        rw.GetAtomWithIdx(int(dummy_idx)).SetAtomMapNum(int(bid))
    return rw.GetMol()

def _find_fragment_in_decomp(frag_info: List[dict], remove_smiles: str) -> int:
    remove_can = _canonical_without_atommap(remove_smiles)
    return next(
        i for i, info in enumerate(frag_info)
        if info["canonical_nomap"] == remove_can
    )


def _collect_partner_isos(
        frag_info: List[dict],
        remove_idx: int,
) -> List[Tuple[int, int]]:

    removed_dummies = _dummy_atoms_with_bond_id(frag_info[remove_idx]["mol"])
    if not removed_dummies:
        return []

    required: List[Tuple[int, int]] = []
    for _didx, bid, _iso, _nb in removed_dummies:
        if bid <= 0:
            continue
        partner_iso = None
        for j, info in enumerate(frag_info):
            if j == remove_idx:
                continue
            for _odx, obid, oiso, _onb in _dummy_atoms_with_bond_id(info["mol"]):
                if obid == bid:
                    partner_iso = int(oiso)
                    break
            if partner_iso is not None:
                break
        if partner_iso is None:
            return []
        required.append((bid, partner_iso))
    return required


def rebuild_fragment(origin: str, remove: str, replace: str, remove_idx: Optional[int] = None) -> Optional[str]:
    frag_info = _decompose_with_bond_ids(origin)

    if remove_idx is None:
        remove_idx = _find_fragment_in_decomp(frag_info, remove)
    else:
        remove_idx = int(remove_idx)

    required = _collect_partner_isos(frag_info, remove_idx)
    rep_mol = Chem.MolFromSmiles(replace)
    rep_mol = _assign_bond_ids_to_replacement(rep_mol, required)

    current = rep_mol
    remaining = [info["mol"] for i, info in enumerate(frag_info) if i != remove_idx]

    guard = 0
    while remaining and guard < 200:
        guard += 1
        current_bids = {bid for _idx, bid, _iso, _nb in _dummy_atoms_with_bond_id(current) if bid > 0}
        connected = False
        for k, frag_mol in enumerate(list(remaining)):
            frag_bids = {bid for _idx, bid, _iso, _nb in _dummy_atoms_with_bond_id(frag_mol) if bid > 0}
            common = sorted(current_bids & frag_bids)
            if not common:
                continue
            joined = _join_on_bond_id(current, frag_mol, common[0])
            if joined is None:
                continue
            current = joined
            remaining.pop(k)
            connected = True
            break
        if not connected:
            return None

    if any(a.GetAtomicNum() == 0 for a in current.GetAtoms()):
        return None
    Chem.SanitizeMol(current)
    return Chem.MolToSmiles(current, canonical=True)


def fragment_classifier(smiles: str) -> str:
    if not smiles:
        return "arm"
    return "arm" if smiles.count('*') == 1 else "linker"


def get_canonical_fragment(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _mol_to_smiles_without_atommap(mol, canonical=True)


def get_core_structure(smiles: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(smiles)
    rw = Chem.RWMol(mol)
    for idx in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0], reverse=True):
        rw.RemoveAtom(idx)
    core = rw.GetMol()
    core.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(core, canonical=True)

def get_attachment_points(mol_smiles: str, fragment_smiles: str) -> List[int]:
    frag_info = _decompose_with_bond_ids(mol_smiles)
    remove_idx = _find_fragment_in_decomp(frag_info, fragment_smiles)
    required = _collect_partner_isos(frag_info, remove_idx)
    return [partner_iso for _bid, partner_iso in required]

def _extract_isos(smiles: str) -> List[int]:
    return [int(m) for m in re.findall(r"\[(\d+)\*]", str(smiles))]

def _can_match_isos(rep_isos: List[int], req_isos: List[int]) -> bool:
    if len(rep_isos) < len(req_isos):
        return False
    used = [False] * len(rep_isos)

    def dfs(i: int) -> bool:
        if i >= len(req_isos):
            return True
        for j, v in enumerate(rep_isos):
            if used[j] or not _are_compatible(v, req_isos[i]):
                continue
            used[j] = True
            if dfs(i + 1):
                return True
            used[j] = False
        return False
    return dfs(0)


def get_candidate_fragments(frag_type: str, brics_nums: List[int]) -> pd.DataFrame:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    path = os.path.join(project_root, "fragments", f"{frag_type}.csv")

    df = pd.read_csv(path)[["smiles"]].copy()
    df["smiles"] = df["smiles"].astype(str)
    df["isos"] = df["smiles"].map(_extract_isos)
    df["n_attach"] = df["isos"].map(len)
    df["vec"] = df["smiles"].map(mol_to_fp)

    required = [int(x) for x in brics_nums]
    mask = df["n_attach"] == len(required)
    if required:
        mask &= df["isos"].map(lambda isos: _can_match_isos(isos, required))

    return df.loc[mask, ["smiles", "vec"]].reset_index(drop=True)
