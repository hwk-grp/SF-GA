# Synergistic Fragment Genetic Algorithm (SF-GA)

A genetic algorithm for generating molecules using synergistic fragment.

## Environment

Create and activate the conda environment:

```
conda env create -f env.yml
conda activate sfga
```

## Run Sample

Default mutation with selection:

```bash
python main.py -i data/sample_input.smi -s True -g 10 -p 5 -o output/sample_selection.csv
```

Peripheral mutation:

```bash
python main.py -i data/sample_input.smi -m peripheral --scaffold data/sample_scaffold.smi -s False -o output/sample_peripheral.csv
```

Skeletal mutation:

```bash
python main.py -i data/sample_input.smi -m skeletal --scaffold data/sample_scaffold.smi -s False -o output/sample_skeletal.csv
```

## Workflow

1. Train the model and obtain the SHAP matrix.

```bash
python train_xgboost.py
```

2. Compute synergy groups.

```bash
python mk_synergy_group.py
```

3. Run the main script.

```bash
python main.py -i data/sample_input.smi #sample
```

Main options:

- `-i`, `--input`: `.smi` file or csv file path. (requirement)
- `-c`, `--smiles-column`: SMILES column name for input csv file.
- `-o`, `--output`: output csv path.
- `-m`, `--method`: mutation method. Omit this option for default fragment mutation.
- `--scaffold`: scaffold `.smi` file used by `peripheral` and `skeletal`.
- `-t`, `--target`: `nonsubs` or `subs`.
- `-s`, `--selection`: `True` writes selected molecules; `False` writes mutation details with synergy scores.
- `-g`, `--n-generation`: number of generations.
- `-p`, `--population`: population size.