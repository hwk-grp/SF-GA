import argparse
from utils.fragment_mutator import FragmentMutationConfig, run_fragment_mutation
from utils.ga_utils.fragment import set_library_variant

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fragment mutation with optional scaffold-aware methods and selection."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="Input smi file or csv file path.",
    )
    parser.add_argument(
        "-c",
        "--smiles-column",
        type=str,
        default="SMILES",
        help="SMILES column name when input is a csv file.",
    )
    parser.add_argument(
        "-m",
        "--method",
        choices=["peripheral", "sim_scaffold"],
        default=None,
        help="Mutation method.",
    )
    parser.add_argument(
        "--scaffold",
        type=str,
        default=None,
        help="Scaffold file whose fragments peripheral must not cut. A .smi file "
             "applies one scaffold to every molecule; a csv file maps row to row "
             "onto the input, so row i of the scaffold csv belongs to row i of the "
             "input and both files must have the same number of rows.",
    )
    parser.add_argument(
        "--scaffold-column",
        type=str,
        default="SMILES",
        help="Scaffold column name when --scaffold is a csv file.",
    )
    parser.add_argument(
        "-t",
        "--target",
        choices=["nonsubs", "subs"],
        default="nonsubs",
        help="Target property to optimize.",
    )
    parser.add_argument(
        "-s",
        "--selection",
        choices=["True", "False"],
        default="True",
        help="Enable selection mode.",
    )
    parser.add_argument(
        "-g",
        "--n-generation",
        type=int,
        default=1,
        help="Number of generations to run.",
    )
    parser.add_argument(
        "-p",
        "--population",
        type=int,
        default=1,
        help="Population size used for elite preservation and fitness-proportionate sampling.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="output/results.csv",
        help="Output csv path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for the initial pool draw and parent sampling.",
    )
    parser.add_argument(
        "--threshold-k",
        type=str,
        default="1",
        help="Candidate cut for discard (mean-k*std) and replace (mean+k*std). "
             "If nothing passes, k is lowered by 1 at a time, relaxing "
             "mu+-sigma -> mu -> 0; this value is where that ladder starts. "
             "'zero' uses an absolute 0 threshold instead, i.e. a sign filter.",
    )
    parser.add_argument(
        "--fragment-library",
        choices=["full", "clean"],
        default="full",
        help="Fragment library variant. full is the unfiltered set "
             "(23,184 arm / 14,677 linker), clean excludes fragments carrying "
             "structural alerts (14,917 / 10,703).",
    )
    parser.add_argument(
        "--scaffold-min-similarity",
        type=float,
        default=0.5,
        help="scaffold only. ECFP4 Tanimoto floor between a generated molecule "
             "and its generation-0 input molecule, not its immediate parent.",
    )

    return parser.parse_args()


def parse_threshold_k(value: str):
    if value is None or str(value).strip().lower() in {"zero", "none", "abs0"}:
        return None
    return float(value)


def main() -> None:
    args = parse_args()
    set_library_variant(args.fragment_library)
    config = FragmentMutationConfig(
        input_source=args.input,
        smiles_column=args.smiles_column,
        target=args.target,
        method=args.method,
        selection=args.selection == "True",
        n_generation=args.n_generation,
        population=args.population,
        output_path=args.output,
        scaffold=args.scaffold,
        scaffold_column=args.scaffold_column,
        seed=args.seed,
        threshold_k=parse_threshold_k(args.threshold_k),
        scaffold_min_similarity=args.scaffold_min_similarity,
    )
    run_fragment_mutation(config)


if __name__ == "__main__":
    main()