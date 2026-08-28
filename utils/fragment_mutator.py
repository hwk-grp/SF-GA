import os
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from rdkit import Chem
from utils.ga_utils.mutation import *
from utils.ga_utils.fragment import *
from utils.ga_utils.evaluate import PgpScorer
from utils.ga_utils.target_scaffold import *
from utils.peripheral import mutate_peripheral_fragment
from utils.sim_scaffold import *

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "data")
SUPPORTING_GROUP_PATH = os.path.join(DATA_DIR, "non_substrate_contribution.csv")
OPPOSING_GROUP_PATH = os.path.join(DATA_DIR, "substrate_contribution.csv")

STATUS_OK = "ok"
STATUS_CANNOT_OPTIMIZE = "cannot optimize more"


@dataclass
class FragmentMutationConfig:
    input_source: str
    smiles_column: str = "SMILES"
    scaffold_column: str = "SMILES"
    target: str = "nonsubs"
    method: Optional[str] = None
    selection: bool = True
    n_generation: int = 10
    population: int = 100
    output_path: str = "output/results.csv"
    scaffold: Optional[str] = None
    seed: Optional[int] = None
    threshold_k: Optional[float] = DEFAULT_THRESHOLD_K
    scaffold_min_similarity: float = DEFAULT_MIN_ORIGIN_SIMILARITY


def resolve_output_paths(config: "FragmentMutationConfig") -> Tuple[str, str]:
    root, ext = os.path.splitext(config.output_path)
    return config.output_path, f"{root}_history{ext or '.csv'}"


def round_score(value):
    if value is None:
        return None
    return round(float(value), 3)

def load_smi(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        smiles = f.readline().strip()
    return [smiles]

def clean_smiles(value) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return ""
    return str(value).strip()

def read_smiles_column(path: str, column: str) -> List[str]:
    df = pd.read_csv(path)
    if column not in df.columns:
        raise ValueError(f"Column not found: {column}")
    return [clean_smiles(value) for value in df[column].tolist()]

def load_input_rows(input_source: str, smiles_column: str = "SMILES") -> Tuple[List[Tuple[int, str]], int]:
    """(row position, smiles) for every non-empty row, plus the source row count."""
    if input_source.lower().endswith(".csv"):
        values = read_smiles_column(input_source, smiles_column)
    else:
        values = load_smi(input_source)
    rows = [(row, smi) for row, smi in enumerate(values) if smi]
    return rows, len(values)

def load_csv(input_source: str, smiles_column: str = "SMILES") -> List[str]:
    rows, _ = load_input_rows(input_source, smiles_column)
    return [smi for _, smi in rows]

def load_scaffolds(
    path: str,
    rows: List[Tuple[int, str]],
    n_input_rows: int,
    scaffold_column: str = "SMILES",
) -> Tuple[Optional[str], Optional[List[Optional[str]]]]:
    """csv scaffolds map row to row onto the input; a .smi scaffold applies to every molecule."""
    if not path.lower().endswith(".csv"):
        return load_smi(path)[0] or None, None

    values = read_smiles_column(path, scaffold_column)
    if len(values) != n_input_rows:
        raise ValueError(
            "Scaffold csv needs one row per input row for row-to-row mapping "
            f"(input rows: {n_input_rows}, scaffold rows: {len(values)})."
        )
    return None, [values[row] or None for row, _ in rows]

def load_matrix(path: str) -> np.ndarray:
    return pd.read_csv(path).to_numpy(dtype=np.float32)

def run_fragment_mutation(config: FragmentMutationConfig, emit_output: bool = True):
    rows, n_input_rows = load_input_rows(config.input_source, config.smiles_column)
    smiles_list = [smi for _, smi in rows]
    sg_data = load_matrix(SUPPORTING_GROUP_PATH)
    og_data = load_matrix(OPPOSING_GROUP_PATH)
    user_scaffold, scaffold_list = (
        load_scaffolds(config.scaffold, rows, n_input_rows, config.scaffold_column)
        if config.scaffold else (None, None)
    )
    result_path, history_path = resolve_output_paths(config)

    scorer = PgpScorer(target=config.target)

    mutator = FragmentMutator(
        sg_data=sg_data,
        og_data=og_data,
        target=config.target,
        method=config.method,
        selection=config.selection,
        user_scaffold=user_scaffold,
        scaffold_list=scaffold_list,
        output_path=None,
        population=config.population,
        seed=config.seed,
        history_path=history_path,
        scorer=scorer,
        threshold_k=config.threshold_k,
        scaffold_min_similarity=config.scaffold_min_similarity,
    )

    result = mutator.run_generations(
        smiles_list=smiles_list,
        n_generation=config.n_generation,
        output_path=result_path,
    )

    if emit_output:
        print(f"Wrote mutation results to: {result_path}")
        print(f"Wrote generation history to: {history_path}")
        if mutator.tracking_path:
            print(f"Wrote individual molecule tracking to: {mutator.tracking_path}")

    return result


class FragmentMutator:
    def __init__(
        self,
        sg_data: np.ndarray,
        og_data: np.ndarray,
        target: str = "nonsubs",
        user_scaffold: Optional[str] = None,
        scaffold_list: Optional[List[Optional[str]]] = None,
        method: Optional[str] = None,
        selection: bool = False,
        output_path: Optional[str] = "output/results.csv",
        population: int = 1,
        seed: Optional[int] = None,
        history_path: Optional[str] = None,
        scorer=None,
        threshold_k: Optional[float] = DEFAULT_THRESHOLD_K,
        scaffold_min_similarity: float = DEFAULT_MIN_ORIGIN_SIMILARITY,
    ):
        self.scaffold_min_similarity = float(scaffold_min_similarity)
        self.tracking_path: Optional[str] = None
        self.threshold_k = threshold_k
        self.sg_data = sg_data
        self.og_data = og_data
        self.target = target
        self.method = method.lower() if isinstance(method, str) else None
        self.selection = bool(selection)
        self.user_scaffold = user_scaffold
        self.scaffold_list = list(scaffold_list) if scaffold_list is not None else None
        self.scaffold_map: Dict[str, str] = {}
        self.output_path = output_path
        self.history_path = history_path
        self.population = max(1, int(population))
        self.scorer = scorer
        self.last_mutation_results: List[dict] = []
        self.last_fitness: Dict[str, float] = {}
        self.target_prob_cache: Dict[str, float] = {}

        self.seed = seed
        self.generation = 0
        self.np_rng = np.random.default_rng(seed) if seed is not None else np.random

    @property
    def prob_column(self) -> str:
        return f"{self.target}_prob"

    @staticmethod
    def canonical(smiles: str) -> Optional[str]:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None

    def register_scaffold(self, smiles: str, scaffold: Optional[str]) -> None:
        if not smiles or not scaffold:
            return
        for key in (smiles, self.canonical(smiles)):
            if key and key not in self.scaffold_map:
                self.scaffold_map[key] = scaffold

    def bind_scaffolds(self, smiles_list: List[str]) -> None:
        """Pin every input molecule to the scaffold sitting on its own row."""
        if self.scaffold_list is None:
            return
        if len(self.scaffold_list) != len(smiles_list):
            raise ValueError(
                "Scaffold rows must match input molecules for row-to-row mapping "
                f"(molecules: {len(smiles_list)}, scaffolds: {len(self.scaffold_list)})."
            )
        for smi, scaffold in zip(smiles_list, self.scaffold_list):
            self.register_scaffold(smi, scaffold)

    def scaffold_for(self, *candidates: Optional[str]) -> Optional[str]:
        if not self.scaffold_map:
            return self.user_scaffold
        for smi in candidates:
            if not smi:
                continue
            if smi in self.scaffold_map:
                return self.scaffold_map[smi]
            canonical = self.canonical(smi)
            if canonical and canonical in self.scaffold_map:
                return self.scaffold_map[canonical]
        return self.user_scaffold

    def propagate_scaffolds(self, results: List[dict]) -> None:
        """A child keeps the scaffold of the input row its lineage started from."""
        if self.scaffold_list is None:
            return
        for result in results:
            parent = result.get("smiles")
            child = result.get("mutated_smiles")
            if not child or child == parent:
                continue
            self.register_scaffold(child, self.scaffold_for(parent))

    def mutate(self, smiles: str) -> dict:
        return self.mutate_batch([smiles])[0]

    @staticmethod
    def worker_count(n_tasks: int) -> int:
        allocated = os.environ.get("SLURM_CPUS_PER_TASK")
        cap = int(allocated) if allocated else (os.cpu_count() or 1)
        return max(1, min(cap, n_tasks))

    def mutate_batch(self, smiles_list: List[str]) -> List:
        smiles_list = list(smiles_list)
        workers = self.worker_count(len(smiles_list))
        tasks = list(enumerate(smiles_list))
        if workers == 1:
            results = [self.mutate_one(task) for task in tasks]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(self.mutate_one, tasks))

        self.inject_target_probs(results, key_in="smiles", key_out="original_target_prob")
        self.inject_target_probs(results, key_in="mutated_smiles", key_out="mutated_target_prob")
        self.propagate_scaffolds(results)
        self.last_mutation_results = results

        if self.selection:
            return self.select_next_generation(smiles_list, results)

        self.write_output_csv(results)

        return results

    def run_generations(
        self,
        smiles_list: List[str],
        n_generation: int = 10,
        output_path: Optional[str] = None,
    ):
        self.bind_scaffolds(smiles_list)
        if self.method == "sim_scaffold":
            return self.run_individual_tracking(
                smiles_list,
                n_generation=n_generation,
                output_path=output_path,
            )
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
        history: List[dict] = []
        max_gen = max(1, int(n_generation))

        for gen in range(max_gen):
            self.generation = gen + 1
            prev_scored = len(self.scorer.scored)
            current_generation = self.mutate_batch(current_generation)
            for index, smi, score in self.scorer.scored[prev_scored:]:
                history.append({
                    "gen": gen + 1,
                    "index": index,
                    "SMILES": smi,
                    self.prob_column: round_score(score),
                })
            if not current_generation:
                break

        self.write_generation_history(history, output_path)

        final_suggestions = self.select_top_molecules(
            current_generation,
            k=self.population,
        )
        result = {
            "final_suggestions": final_suggestions,
            "fitness": {
                smi: round_score(self.last_fitness.get(smi))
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
        history: List[dict] = []
        original_output_path = self.output_path
        self.output_path = None
        max_gen = max(1, int(n_generation))

        try:
            for gen in range(max_gen):
                self.generation = gen + 1
                results = self.mutate_batch(current_generation)
                for result in results:
                    result["generation"] = gen + 1
                    history.append({
                        "gen": gen + 1,
                        "SMILES": result.get("mutated_smiles"),
                        self.prob_column: round_score(result.get("mutated_target_prob")),
                    })
                all_results.extend(results)
                current_generation = self.update_parents_by_fitness(results)
                if not current_generation:
                    break
        finally:
            self.output_path = original_output_path

        self.write_output_csv(all_results, output_path)
        self.write_generation_history(history, output_path)
        return all_results

    def run_individual_tracking(
        self,
        smiles_list: List[str],
        n_generation: int = 1,
        output_path: Optional[str] = None,
    ) -> dict:
        n_generation = max(1, int(n_generation))
        lineages = [
            {"origin": smi, "current": smi, "alive": True, "stopped_at": None}
            for smi in smiles_list
        ]
        if not lineages:
            return {"final_suggestions": [], "fitness": {}, "tracking": []}

        origin_probs = self.target_probs_for([lin["origin"] for lin in lineages])
        for lineage, prob in zip(lineages, origin_probs):
            lineage["origin_prob"] = float(prob)
            lineage["current_prob"] = float(prob)

        records: List[dict] = []
        history: List[dict] = []
        for gen in range(1, n_generation + 1):
            self.generation = gen
            prev_scored = len(self.scorer.scored)

            active = [i for i, lineage in enumerate(lineages) if lineage["alive"]]
            results = self.mutate_batch_tracked(
                [(lineages[i]["current"], lineages[i]["origin"]) for i in active]
            )
            result_by_index = dict(zip(active, results))

            for index, lineage in enumerate(lineages):
                parent = lineage["current"]
                parent_prob = lineage["current_prob"]
                result = result_by_index.get(index)

                if result is not None:
                    if result.get("status") == STATUS_CANNOT_OPTIMIZE:
                        lineage["alive"] = False
                        lineage["stopped_at"] = gen
                    elif float(result["mutated_target_prob"]) > float(result["original_target_prob"]):
                        lineage["current"] = result["mutated_smiles"]
                        lineage["current_prob"] = float(result["mutated_target_prob"])

                records.append(
                    self.tracking_record(gen, lineage, parent, parent_prob, result)
                )

            for index, smi, score in self.scorer.scored[prev_scored:]:
                history.append({"gen": gen, "index": index, "SMILES": smi,
                                self.prob_column: round_score(score)})

            if not any(lineage["alive"] for lineage in lineages):
                for remaining_gen in range(gen + 1, n_generation + 1):
                    for lineage in lineages:
                        records.append(
                            self.tracking_record(
                                remaining_gen, lineage,
                                lineage["current"], lineage["current_prob"], None,
                            )
                        )
                break

        self.write_generation_history(history, output_path)
        self.write_individual_tracking_csv(records, output_path)

        final_suggestions = self.select_top_molecules(
            [lineage["current"] for lineage in lineages],
            k=self.population,
        )
        self.write_selection_csv(final_suggestions, output_path)
        return {
            "final_suggestions": final_suggestions,
            "fitness": {
                smi: round_score(self.last_fitness.get(smi))
                for smi in final_suggestions
                if self.last_fitness.get(smi) is not None
            },
            "tracking": records,
        }

    def tracking_record(
        self,
        gen: int,
        lineage: dict,
        parent: str,
        parent_prob: Optional[float],
        result: Optional[dict],
    ) -> dict:
        record = {
            "original_SMILES": lineage["origin"],
            "parent_SMILES": parent,
            "parent_prob": round_score(parent_prob),
            "gen": gen,
            "discard": None,
            "discard_synergy": None,
            "replace": None,
            "replace_synergy": None,
            "generated_SMILES": STATUS_CANNOT_OPTIMIZE,
            "generated_prob": None,
            "similarity": None,
        }
        if result is None or result.get("status") == STATUS_CANNOT_OPTIMIZE:
            return record

        record.update({
            "discard": result.get("discard_smiles"),
            "discard_synergy": round_score(result.get("discard_synergy_score")),
            "replace": result.get("replacement"),
            "replace_synergy": round_score(result.get("replace_synergy_score")),
            "generated_SMILES": result.get("mutated_smiles"),
            "generated_prob": round_score(result.get("mutated_target_prob")),
            "similarity": round_score(result.get("origin_similarity")),
        })
        return record

    def write_individual_tracking_csv(
        self,
        records: List[dict],
        output_path: Optional[str] = None,
    ) -> None:
        base = output_path or self.output_path
        if not base:
            return
        root, ext = os.path.splitext(base)
        path = f"{root}_tracking{ext or '.csv'}"
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        fields = [
            "original_SMILES",
            "parent_SMILES",
            "parent_prob",
            "gen",
            "discard",
            "discard_synergy",
            "replace",
            "replace_synergy",
            "generated_SMILES",
            "generated_prob",
            "similarity",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for record in records:
                writer.writerow(record)
        self.tracking_path = path

    def write_generation_history(
        self,
        history: List[dict],
        output_path: Optional[str] = None,
    ) -> None:
        path = self.history_path
        if not path:
            base = output_path or self.output_path
            if not base:
                return
            root, ext = os.path.splitext(base)
            path = f"{root}_history{ext or '.csv'}"
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        fields = ["gen", "index", "SMILES", self.prob_column]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for record in history:
                writer.writerow(record)

    @staticmethod
    def unchanged(smi: str) -> dict:
        return {
            "smiles": smi,
            "discard_smiles": None,
            "discard_synergy_score": None,
            "replacement": None,
            "replace_synergy_score": None,
            "mutated_smiles": smi,
            "status": STATUS_OK,
        }

    @staticmethod
    def cannot_optimize(smi: str) -> dict:
        return {
            "smiles": smi,
            "discard_smiles": None,
            "discard_synergy_score": None,
            "replacement": None,
            "replace_synergy_score": None,
            "mutated_smiles": None,
            "origin_similarity": None,
            "attempts": None,
            "status": STATUS_CANNOT_OPTIMIZE,
        }

    def mutate_batch_tracked(self, pairs: List[Tuple[str, str]]) -> List[dict]:
        if not pairs:
            return []

        tasks = [(index, current, origin) for index, (current, origin) in enumerate(pairs)]
        workers = self.worker_count(len(tasks))
        if workers == 1:
            results = [self.mutate_one_tracked(task) for task in tasks]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(self.mutate_one_tracked, tasks))

        self.inject_target_probs(results, key_in="smiles", key_out="original_target_prob")
        self.inject_target_probs(results, key_in="mutated_smiles", key_out="mutated_target_prob")
        self.propagate_scaffolds(results)
        self.last_mutation_results = results
        return results

    def mutate_one_tracked(self, task: Tuple[int, str, str]) -> dict:
        index, smi, origin = task
        if self.method == "sim_scaffold":
            return self.mutate_one_scaffold(smi, random, origin_smiles=origin)
        return self.mutate_one((index, smi))

    def mutate_one(self, task: Tuple[int, str]) -> dict:
        index, smi = task
        rng = random

        if self.method == "peripheral":
            return self.mutate_one_peripheral(smi, rng)

        if self.method == "sim_scaffold":
            return self.mutate_one_scaffold(smi, rng)

        out = discard_fragment(
            smi,
            self.sg_data,
            self.og_data,
            self.scaffold_for(smi),
            rng=rng,
            threshold_k=self.threshold_k,
        )
        if out is None:
            return self.unchanged(smi)

        discarded, discard_score, pw, nw, frag_idx = out
        replacement_out = mutate_fragment(smi, discarded, pw, nw, rng=rng,
                                          threshold_k=self.threshold_k)
        if replacement_out is None:
            return self.unchanged(smi)
        replacement, replace_score = replacement_out

        rebuilt = rebuild_fragment(smi, discarded, replacement, remove_idx=frag_idx)
        return {
            "smiles": smi,
            "discard_smiles": discarded,
            "discard_synergy_score": float(discard_score),
            "replacement": replacement,
            "replace_synergy_score": float(replace_score),
            "mutated_smiles": rebuilt if rebuilt else smi,
        }

    def mutate_one_peripheral(self, smi: str, rng=random) -> dict:
        out = mutate_peripheral_fragment(
            smi,
            self.sg_data,
            self.og_data,
            self.scaffold_for(smi),
            rng=rng,
            threshold_k=self.threshold_k,
        )
        if out is None:
            return self.unchanged(smi)

        discarded, discard_score, replacement, replace_score, mutated_smiles = out
        return {
            "smiles": smi,
            "discard_smiles": discarded,
            "discard_synergy_score": float(discard_score),
            "replacement": replacement,
            "replace_synergy_score": float(replace_score),
            "mutated_smiles": mutated_smiles if mutated_smiles else smi,
        }

    def mutate_one_scaffold(self, smi: str, rng=random, origin_smiles: Optional[str] = None) -> dict:
        out = mutate_scaffold_fragment(
            smi,
            self.sg_data,
            self.og_data,
            scaffold=self.scaffold_for(smi, origin_smiles),
            origin_smiles=origin_smiles or smi,
            min_origin_similarity=self.scaffold_min_similarity,
            rng=rng,
            threshold_k=self.threshold_k,
        )
        if out is None:
            return self.cannot_optimize(smi)

        return {
            "smiles": smi,
            "discard_smiles": out["discarded"],
            "discard_synergy_score": float(out["discard_score"]),
            "replacement": out["replacement"],
            "replace_synergy_score": float(out["replace_score"]),
            "mutated_smiles": out["mutated_smiles"],
            "origin_similarity": float(out["origin_similarity"]),
            "attempts": int(out["attempts"]),
            "status": STATUS_OK,
        }

    def inject_target_probs(self, results: List[dict], key_in: str, key_out: str) -> None:
        probs = self.target_probs_for([r[key_in] for r in results])
        for result, prob in zip(results, probs):
            result[key_out] = float(prob)

    def remember_target_prob(self, smiles: str, prob: float) -> None:
        if not smiles:
            return
        value = float(prob)
        self.target_prob_cache[smiles] = value

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return
        self.target_prob_cache[Chem.MolToSmiles(mol, canonical=True)] = value

    def target_probs_for(self, smiles_list: List[str]) -> np.ndarray:
        missing = []
        seen_missing = set()
        for smi in smiles_list:
            if not smi or smi in self.target_prob_cache:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            canonical = Chem.MolToSmiles(mol, canonical=True)
            if canonical in self.target_prob_cache:
                self.target_prob_cache[smi] = self.target_prob_cache[canonical]
                continue
            if smi not in seen_missing:
                missing.append(smi)
                seen_missing.add(smi)

        if missing:
            probs = np.asarray(self.scorer.score_list(missing)).ravel()
            for smi, prob in zip(missing, probs):
                self.remember_target_prob(smi, float(prob))

        values = []
        for smi in smiles_list:
            if smi in self.target_prob_cache:
                values.append(self.target_prob_cache[smi])
                continue
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is not None:
                canonical = Chem.MolToSmiles(mol, canonical=True)
                if canonical in self.target_prob_cache:
                    values.append(self.target_prob_cache[canonical])
                    continue
            values.append(float("nan"))
        return np.asarray(values, dtype=np.float64)

    def write_output_csv(self, results: List[dict], output_path: Optional[str] = None) -> None:
        if output_path is not None:
            self.output_path = output_path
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
                    "generation",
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
                    "generation": result.get("generation"),
                    "original_SMILES": result.get("smiles"),
                    "original_prob": round_score(result.get("original_target_prob")),
                    "discard": result.get("discard_smiles"),
                    "d_synergy_score": round_score(result.get("discard_synergy_score")),
                    "replace": result.get("replacement"),
                    "r_synergy_score": round_score(result.get("replace_synergy_score")),
                    "mutated_SMILES": result.get("mutated_smiles"),
                    "mutated_prob": round_score(result.get("mutated_target_prob")),
                })

    def write_selection_csv(self, smiles_list: List[str], output_path: Optional[str] = None) -> None:
        path = output_path or self.output_path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["SMILES", self.prob_column])
            writer.writeheader()
            for smi in smiles_list:
                writer.writerow({
                    "SMILES": smi,
                    self.prob_column: round_score(self.last_fitness[smi]),
                })

    @staticmethod
    def update_parents_by_fitness(results: List[dict]) -> List[str]:
        return [
            result["mutated_smiles"]
            if result["mutated_target_prob"] > result["original_target_prob"]
            else result["smiles"]
            for result in results
        ]

    def select_next_generation(self, parents: List[str], results: List[dict]) -> List[str]:
        candidates = list(parents)
        candidates.extend(
            result["mutated_smiles"]
            for result in results
            if result.get("mutated_smiles")
        )

        unique_mols = self.remove_duplicates(candidates)
        valid_mols = [m for m in unique_mols if self.is_valid_rdkit_mol(m)]
        if not valid_mols:
            self.last_fitness = {}
            return []

        probs = self.target_probs_for(valid_mols)

        fitness = {m: float(p) for m, p in zip(valid_mols, probs)}
        self.last_fitness = fitness

        n_elite = min(self.population, len(valid_mols))
        elite = sorted(valid_mols, key=lambda m: fitness[m], reverse=True)[:n_elite]

        remaining = [m for m in valid_mols if m not in set(elite)]
        sampled = self.fitness_proportionate_sample(remaining, fitness, self.population)
        return elite + sampled

    def select_top_molecules(self, smiles_list: List[str], k: int) -> List[str]:
        valid_mols = [
            smi for smi in self.remove_duplicates(smiles_list)
            if self.is_valid_rdkit_mol(smi)
        ]
        if not valid_mols or k <= 0:
            self.last_fitness = {}
            return []

        probs = self.target_probs_for(valid_mols)

        fitness = {m: float(p) for m, p in zip(valid_mols, probs)}
        self.last_fitness = fitness
        return sorted(valid_mols, key=lambda m: fitness[m], reverse=True)[:min(k, len(valid_mols))]

    @staticmethod
    def remove_duplicates(candidates: List[str]) -> List[str]:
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
    def is_valid_rdkit_mol(smiles: str) -> bool:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        return mol is not None

    def fitness_proportionate_sample(
        self,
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

        sampled_indices = self.np_rng.choice(
            np.arange(len(remaining)),
            size=sample_size,
            replace=False,
            p=weights,
        )
        return [remaining[int(i)] for i in sampled_indices]
