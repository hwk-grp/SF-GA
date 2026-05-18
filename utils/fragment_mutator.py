import os
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from rdkit import Chem
from utils.ga_utils.mutation import *
from utils.ga_utils.fragment import *
from utils.ga_utils.evaluate import cal_target_prob
from utils.ga_utils.scaffold import *
from utils.peripheral import mutate_peripheral_fragment
from utils.skeletal import *


@dataclass
class FragmentMutationConfig:
    input_source: str
    smiles_column: str = "SMILES"
    supporting_group_path: str = "data/non_substrate_contribution.csv"
    opposing_group_path: str = "data/substrate_contribution.csv"
    target: str = "nonsubs"
    method: Optional[str] = None
    selection: bool = True
    n_generation: int = 10
    population: int = 100
    output_path: str = "output/results.csv"
    scaffold: Optional[str] = None


def _round_score(value):
    if value is None:
        return None
    return round(float(value), 3)

def load_smi(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        smiles = f.readline().strip()
    return [smiles]

def load_csv(input_source: str, smiles_column: str = "SMILES") -> List[str]:
    if input_source.lower().endswith(".csv"):
        df = pd.read_csv(input_source)
        if smiles_column not in df.columns:
            raise ValueError(f"Column not found: {smiles_column}")
        return [str(smi).strip() for smi in df[smiles_column].dropna().tolist() if str(smi).strip()]
    return load_smi(input_source)

def load_matrix(path: str) -> np.ndarray:
    return pd.read_csv(path).to_numpy(dtype=np.float32)

def run_fragment_mutation(config: FragmentMutationConfig, emit_output: bool = True):
    smiles_list = load_csv(config.input_source, config.smiles_column)
    sg_data = load_matrix(config.supporting_group_path)
    og_data = load_matrix(config.opposing_group_path)
    user_scaffold = load_smi(config.scaffold)[0] if config.scaffold else None

    mutator = FragmentMutator(
        sg_data=sg_data,
        og_data=og_data,
        target=config.target,
        method=config.method,
        selection=config.selection,
        user_scaffold=user_scaffold,
        output_path=None,
        population=config.population,
    )

    result = mutator.run_generations(
        smiles_list=smiles_list,
        n_generation=config.n_generation,
        output_path=config.output_path,
    )

    if emit_output:
        print(f"Wrote mutation results to: {config.output_path}")

    return result


class FragmentMutator:
    def __init__(
        self,
        sg_data: np.ndarray,
        og_data: np.ndarray,
        target: str = "nonsubs",
        user_scaffold: Optional[str] = None,
        method: Optional[str] = None,
        selection: bool = False,
        output_path: Optional[str] = "output/results.csv",
        population: int = 1,
    ):
        self.sg_data = sg_data
        self.og_data = og_data
        self.target = target
        self.method = method.lower() if isinstance(method, str) else None
        self.selection = bool(selection)
        self.user_scaffold = user_scaffold
        self.output_path = output_path
        self.population = max(1, int(population))
        self.last_mutation_results: List[dict] = []
        self.last_fitness: Dict[str, float] = {}

    def mutate(self, smiles: str) -> dict:
        return self.mutate_batch([smiles])[0]

    def mutate_batch(self, smiles_list: List[str]) -> List:
        workers = max(1, min(os.cpu_count() or 1, len(smiles_list)))
        if workers == 1:
            results = [self._mutate_one(smi) for smi in smiles_list]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(self._mutate_one, smiles_list))

        self._inject_target_probs(results, key_in="smiles", key_out="original_target_prob")
        self._inject_target_probs(results, key_in="mutated_smiles", key_out="mutated_target_prob")
        self.last_mutation_results = results

        if self.selection:
            return self._select_next_generation(smiles_list, results)

        self._write_output_csv(results)

        return results

    def run_generations(
        self,
        smiles_list: List[str],
        n_generation: int = 10,
        output_path: Optional[str] = None,
    ):
        if self.selection:
            return self.run_selection(
                smiles_list,
                n_generation=n_generation,
                output_path=output_path,
            )
        return self.run_without_selection(
            smiles_list,
            n_generation=n_generation,
            output_path=output_path,
        )

    def run_selection(
        self,
        smiles_list: List[str],
        n_generation: int = 10,
        output_path: Optional[str] = None,
    ) -> dict:
        current_generation = smiles_list
        for _gen in range(max(1, int(n_generation))):
            current_generation = self.mutate_batch(current_generation)
            if not current_generation:
                break

        final_suggestions = self.select_top_molecules(
            current_generation,
            k=self.population,
        )
        result = {
            "final_suggestions": final_suggestions,
            "fitness": {
                smi: _round_score(self.last_fitness.get(smi))
                for smi in final_suggestions
                if self.last_fitness.get(smi) is not None
            },
        }
        self.write_selection_csv(final_suggestions, output_path)
        return result

    def run_without_selection(
        self,
        smiles_list: List[str],
        n_generation: int = 10,
        output_path: Optional[str] = None,
    ) -> List[dict]:
        current_generation = smiles_list
        all_results = []
        original_output_path = self.output_path
        self.output_path = None

        try:
            for _gen in range(max(1, int(n_generation))):
                results = self.mutate_batch(current_generation)
                all_results.extend(results)
                current_generation = self._update_parents_by_fitness(results)
                if not current_generation:
                    break
        finally:
            self.output_path = original_output_path

        self.write_output_csv(all_results, output_path)
        return all_results

    def _mutate_one(self, smi: str) -> dict:
        if self.method == "peripheral":
            return self._mutate_one_peripheral(smi)

        if self.method == "skeletal":
            return self._mutate_one_skeletal(smi)

        out = discard_fragment(
            smi,
            self.sg_data,
            self.og_data,
            self.user_scaffold,
        )
        discarded, discard_score, pw, nw, frag_idx = out
        replacement_out = mutate_fragment(smi, discarded, pw, nw)
        replacement, replace_score = replacement_out

        return {
            "smiles": smi,
            "discard_smiles": discarded,
            "discard_synergy_score": float(discard_score),
            "replacement": replacement,
            "replace_synergy_score": float(replace_score),
            "mutated_smiles": rebuild_fragment(smi, discarded, replacement, remove_idx=frag_idx),
        }

    def _mutate_one_peripheral(self, smi: str) -> dict:
        out = mutate_peripheral_fragment(
            smi,
            self.sg_data,
            self.og_data,
            self.user_scaffold,
        )

        discarded, discard_score, replacement, replace_score, mutated_smiles = out
        return {
            "smiles": smi,
            "discard_smiles": discarded,
            "discard_synergy_score": float(discard_score),
            "replacement": replacement,
            "replace_synergy_score": float(replace_score),
            "mutated_smiles": mutated_smiles,
        }

    def _mutate_one_skeletal(self, smi: str) -> dict:
        out = mutate_skeletal_fragment(
            smi,
            self.sg_data,
            self.og_data,
            self.user_scaffold,
        )
        if out is None:
            return {
                "smiles": smi,
                "discard_smiles": None,
                "discard_synergy_score": None,
                "replacement": None,
                "replace_synergy_score": None,
                "mutated_smiles": smi,
            }

        discarded, discard_score, replacement, replace_score, mutated_smiles = out
        return {
            "smiles": smi,
            "discard_smiles": discarded,
            "discard_synergy_score": float(discard_score),
            "replacement": replacement,
            "replace_synergy_score": float(replace_score),
            "mutated_smiles": mutated_smiles,
        }

    def _inject_target_probs(self, results: List[dict], key_in: str, key_out: str) -> None:
        probs = np.asarray(cal_target_prob([r[key_in] for r in results], self.target)).ravel()
        for result, prob in zip(results, probs):
            result[key_out] = float(prob)

    def _write_output_csv(self, results: List[dict]) -> None:
        if not self.output_path:
            return

        path = self.output_path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "original_SMILES",
                    "original_prob",
                    "discard",
                    "d_synergy_score",
                    "replace",
                    "r_synergy_score",
                    "mutated_SMILES",
                    "mutated_prob",
                ],
            )
            writer.writeheader()
            for result in results:
                writer.writerow({
                    "original_SMILES": result.get("smiles"),
                    "original_prob": _round_score(result.get("original_target_prob")),
                    "discard": result.get("discard_smiles"),
                    "d_synergy_score": _round_score(result.get("discard_synergy_score")),
                    "replace": result.get("replacement"),
                    "r_synergy_score": _round_score(result.get("replace_synergy_score")),
                    "mutated_SMILES": result.get("mutated_smiles"),
                    "mutated_prob": _round_score(result.get("mutated_target_prob")),
                })

    def write_output_csv(self, results: List[dict], output_path: Optional[str] = None) -> None:
        if output_path is not None:
            self.output_path = output_path
        self._write_output_csv(results)

    def write_selection_csv(self, smiles_list: List[str], output_path: Optional[str] = None) -> None:
        path = output_path or self.output_path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["SMILES", "target_prob"])
            writer.writeheader()
            for smi in smiles_list:
                writer.writerow({
                    "SMILES": smi,
                    "target_prob": _round_score(self.last_fitness[smi]),
                })

    @staticmethod
    def _update_parents_by_fitness(results: List[dict]) -> List[str]:
        return [
            result["mutated_smiles"]
            if result["mutated_target_prob"] > result["original_target_prob"]
            else result["smiles"]
            for result in results
        ]

    def _select_next_generation(self, parents: List[str], results: List[dict]) -> List[str]:
        candidates = list(parents)
        candidates.extend(
            result["mutated_smiles"]
            for result in results
            if result.get("mutated_smiles")
        )

        unique_mols = self._remove_duplicates(candidates)
        valid_mols = [m for m in unique_mols if self._is_valid_rdkit_mol(m)]
        if not valid_mols:
            self.last_fitness = {}
            return []

        probs = np.asarray(cal_target_prob(valid_mols, self.target)).ravel()

        fitness = {m: float(p) for m, p in zip(valid_mols, probs)}
        self.last_fitness = fitness

        n_elite = min(self.population, len(valid_mols))
        elite = sorted(valid_mols, key=lambda m: fitness[m], reverse=True)[:n_elite]

        remaining = [m for m in valid_mols if m not in set(elite)]
        n_sample = self.population
        sampled = self._fitness_proportionate_sample(remaining, fitness, n_sample)
        return elite + sampled

    def select_top_molecules(self, smiles_list: List[str], k: int) -> List[str]:
        valid_mols = [
            smi for smi in self._remove_duplicates(smiles_list)
            if self._is_valid_rdkit_mol(smi)
        ]
        if not valid_mols or k <= 0:
            self.last_fitness = {}
            return []

        probs = np.asarray(cal_target_prob(valid_mols, self.target)).ravel()

        fitness = {m: float(p) for m, p in zip(valid_mols, probs)}
        self.last_fitness = fitness
        return sorted(valid_mols, key=lambda m: fitness[m], reverse=True)[:min(k, len(valid_mols))]

    @staticmethod
    def _remove_duplicates(candidates: List[str]) -> List[str]:
        seen = set()
        unique_mols = []
        for smi in candidates:
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is None:
                continue
            can = Chem.MolToSmiles(mol, canonical=True)
            if can in seen:
                continue
            seen.add(can)
            unique_mols.append(can)
        return unique_mols

    @staticmethod
    def _is_valid_rdkit_mol(smiles: str) -> bool:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        return mol is not None

    @staticmethod
    def _fitness_proportionate_sample(
        remaining: List[str],
        fitness: Dict[str, float],
        n_sample: int,
    ) -> List[str]:
        if not remaining or n_sample <= 0:
            return []

        sample_size = min(n_sample, len(remaining))
        weights = np.asarray([max(fitness[m], 0.0) for m in remaining], dtype=np.float64)
        if not np.isfinite(weights).all() or float(weights.sum()) <= 0:
            weights = np.ones(len(remaining), dtype=np.float64)
        weights = weights / weights.sum()

        sampled_indices = np.random.choice(
            np.arange(len(remaining)),
            size=sample_size,
            replace=False,
            p=weights,
        )
        return [remaining[int(i)] for i in sampled_indices]
