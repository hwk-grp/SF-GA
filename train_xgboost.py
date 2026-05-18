import os
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(f"{ROOT_DIR}/data", exist_ok=True)
os.makedirs(f"{ROOT_DIR}/model", exist_ok=True)

def smiles_to_maccs(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fp = MACCSkeys.GenMACCSKeys(mol)
    arr = np.zeros(167, dtype=np.int8)
    for bit in fp.GetOnBits():
        arr[bit] = 1
    return arr

df = pd.read_csv(f"{ROOT_DIR}/data/P_gp_subs.csv")
df["fp"] = df["SMILES"].map(smiles_to_maccs)
df = df.dropna(subset=["fp"]).copy()
print(f"valid molecules: {len(df)}")

train_df, test_df = train_test_split(
    df,
    test_size=0.1,
    random_state=2026,
    stratify=df["bioclass"],
)

X_train = np.stack(train_df["fp"].to_numpy())
y_train = train_df["bioclass"].to_numpy()

X_test = np.stack(test_df["fp"].to_numpy())
y_test = test_df["bioclass"].to_numpy()

fp_df = pd.DataFrame(X_train, columns=[str(i) for i in range(X_train.shape[1])])
fp_df.to_csv(f"{ROOT_DIR}/data/fingerprints.csv", index=False)

def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 6),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
        "random_state": 2026,
        "eval_metric": "auc",
        "verbosity": 0,
    }
    clf = xgb.XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    return cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc").mean()

study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=2026),
)
study.optimize(objective, n_trials=100, show_progress_bar=False)

print(f"best cv auc: {study.best_value:.4f}")
print(study.best_params)

model = xgb.XGBClassifier(
    **study.best_params,
    random_state=2026,
    eval_metric="auc",
    verbosity=0,
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f"auc: {roc_auc_score(y_test, y_prob):.4f}")
print(f"acc: {accuracy_score(y_test, y_pred):.4f}")

model.save_model(f"{ROOT_DIR}/model/xgboost_pgp.json")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_train)
if isinstance(shap_values, list):
    shap_values = shap_values[1]

shap_df = pd.DataFrame(shap_values, columns=[str(i) for i in range(shap_values.shape[1])])
shap_df.to_csv(f"{ROOT_DIR}/data/shap_matrix.csv", index=False)
