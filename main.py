import argparse
from utils.fragment_mutator import FragmentMutationConfig, run_fragment_mutation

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
        choices=["peripheral", "skeletal"],
        default=None,
        help="Mutation method.",
    )
    parser.add_argument(
        "--scaffold",
        type=str,
        default=None,
        help="Single scaffold SMILES or .smi file used by peripheral or skeletal methods.",
    )
    parser.add_argument(
        "-sg",
        "--supporting-group",
        type=str,
        default="data/non_substrate_contribution.csv",
        help="Path to supporting synergy group csv file.",
    )
    parser.add_argument(
        "-og",
        "--opposing-group",
        type=str,
        default="data/substrate_contribution.csv",
        help="Path to opposing synergy group csv file.",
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

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = FragmentMutationConfig(
        input_source=args.input,
        smiles_column=args.smiles_column,
        supporting_group_path=args.supporting_group,
        opposing_group_path=args.opposing_group,
        target=args.target,
        method=args.method,
        selection=args.selection == "True",
        n_generation=args.n_generation,
        population=args.population,
        output_path=args.output,
        scaffold=args.scaffold,
    )
    run_fragment_mutation(config)


if __name__ == "__main__":
    main()
