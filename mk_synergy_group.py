import os
import numpy
import pandas
from pathlib import Path

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

fp_path = f"{ROOT_DIR}/data/fingerprints.csv"
shap_path = f"{ROOT_DIR}/data/shap_matrix.csv"

fp_data = numpy.array(pandas.read_csv(fp_path))
shap_data = numpy.array(pandas.read_csv(shap_path))

n_bits = 167

sup_synergy_rows = []  
opp_synergy_rows = []

for bit in range(n_bits):
    present = fp_data[:, bit] == 1
    indices = numpy.where(present)[0]
    if len(indices) == 0:
        continue

    SHAP_value_bit = shap_data[indices, bit]

    mean = numpy.mean(SHAP_value_bit)
    std  = numpy.std(SHAP_value_bit)
    if std == 0:
        continue

    contribution = 1 if mean > 0 else 0

    if contribution == 1:
        upper_bound = mean + std
        upper_row_idx = numpy.where(SHAP_value_bit >= upper_bound)[0]
        num_upper_bound = len(upper_row_idx)
        if num_upper_bound == 0:
            continue
        lower_row_idx = numpy.argsort(SHAP_value_bit, kind="stable")[:num_upper_bound]
    else:
        under_bound = mean - std
        lower_row_idx = numpy.where(SHAP_value_bit <= under_bound)[0]
        num_under_bound = len(lower_row_idx)
        if num_under_bound == 0:
            continue
        upper_row_idx = numpy.argsort(SHAP_value_bit, kind="stable")[-num_under_bound:]

    mean_ub = fp_data[indices[upper_row_idx]].mean(axis=0)
    mean_lb = fp_data[indices[lower_row_idx]].mean(axis=0)

    synergy_effect = numpy.nan_to_num(mean_ub - mean_lb)

    eff_mean = numpy.mean(synergy_effect)
    eff_std  = numpy.std(synergy_effect)

    opposing_group  = numpy.where(synergy_effect > eff_mean + eff_std)[0]
    supporting_group = numpy.where(synergy_effect < eff_mean - eff_std)[0]

    opposing_group  = [b for b in opposing_group  if b != bit]
    supporting_group = [b for b in supporting_group if b != bit]

    for synergy_bit in opposing_group:
        opp_synergy_rows.append((bit, synergy_bit))
    for synergy_bit in supporting_group:
        sup_synergy_rows.append((bit, synergy_bit))

opp_matrix = numpy.zeros((n_bits, n_bits), dtype=int)
for bit, synergy_bit in opp_synergy_rows:
    opp_matrix[bit, synergy_bit] = 1

sup_matrix = numpy.zeros((n_bits, n_bits), dtype=int)
for bit, synergy_bit in sup_synergy_rows:
    sup_matrix[bit, synergy_bit] = 1

pandas.DataFrame(opp_matrix).to_csv(f"{ROOT_DIR}/data/substrate_contribution.csv", index=False)
pandas.DataFrame(sup_matrix).to_csv(f"{ROOT_DIR}/data/non_substrate_contribution.csv", index=False)
