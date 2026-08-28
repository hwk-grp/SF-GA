# Synergistic Fragment Genetic Algorithm (SF-GA)

A genetic algorithm for generating molecules using synergistic fragments.


| Method         | Behaviour                                                                                                                                                                |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| default        | Any BRICS fragment can be cut.                                                                                                                                           |
| `peripheral`   | Terminal fragments only; the scaffold survives.                                                                                                                          |
| `sim_scaffold` | Fragments overlapping the molecule's Bemis-Murcko core. A child is kept only if the core changes and ECFP4 similarity to the input molecule stays at or above the floor. |




## Environment

```
conda env create -f env.yml
conda activate sfga
```



## Workflow

1. Train the model and obtain the SHAP matrix.

```bash
python train_xgboost.py
```

1. Compute synergy groups.

```bash
python mk_synergy_group.py
```

1. Run the main script.

```bash
python main.py -i data/sample_input.smi #sample
```



## Example

Check `Example.ipynb` file.

## Run Sample

```bash
# default mutation with selection
python main.py -i data/sample_input.csv -s True -g 5 -p 10 -o output/sample_selection.csv

# individual optimization, writing mutation details with synergy scores
python main.py -i data/sample_input.csv -s False -g 5 -p 10 -o output/sample_individual.csv

# peripheral editing on the filtered fragment pool
python main.py -i data/sample_input.csv -m peripheral --fragment-library clean \
    -g 5 -p 10 -o output/sample_peripheral.csv

# scaffold  editing on the filtered fragment pool
python main.py -i data/sample_input.csv -m scaffold --fragment-library clean \
    -g 5 -p 10 -o output/sample_scaffold.csv

# row-to-row scaffolds
python main.py -i data/sample_input.csv -m peripheral --scaffold data/sample_scaffold.csv \
    -g 5 -p 10 -o output/sample_row_scaffold.csv
```



## Main options

- `-i`, `--input`: `.smi` file or csv file path. (requirement)
- `-c`, `--smiles-column`: SMILES column name for input csv file.
- `-o`, `--output`: output csv path.
- `-m`, `--method`: `peripheral` or `sim_scaffold`. Omit for default fragment mutation.
- `--scaffold`: define scaffold. `.smi` applies one scaffold to every molecule. `csv` maps row to row onto the input.
- `--scaffold-column`: scaffold column name for csv `--scaffold`.
- `-t`, `--target`: `nonsubs` or `subs`.
- `-s`, `--selection`: `True` writes selected molecules; `False` writes mutation details with synergy scores.
- `-g`, `--n-generation`: number of generations.
- `-p`, `--population`: population size.
- `--fragment-library`: `full` (default) or `clean`.
- `--threshold-k`: candidate cut for discard (`mean - k*std`) and replace (`mean + k*std`). Default `1`.
- `--scaffold-min-similarity`: `scaffold` acceptance floor against the input molecule. Default `0.5`.
- `--seed`: random seed.

`python main.py --help` lists all of them.

## Fragment library


| `--fragment-library` | File                                 | Fragments                                            |
| -------------------- | ------------------------------------ | ---------------------------------------------------- |
| `full` (default)     | `arm.pkl` / `linker.pkl`             | 23,184 / 14,677                                      |
| `clean`              | `arm_clean.pkl` / `linker_clean.pkl` | 14,917 / 10,703, PAINS / NIH / Brenk alerts excluded |


