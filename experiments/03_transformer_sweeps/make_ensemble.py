from pathlib import Path
import pandas as pd

# Mets ici les numéros à combiner
RUN_IDS = [1, 2, 3, 5, 13]

BASE_DIR = Path("outputs_priority_variants/runs")
OUT_NAME = "ensemble_" + "_".join(f"X{i}" for i in RUN_IDS)

run_dirs = []

for i in RUN_IDS:
    matches = sorted(BASE_DIR.glob(f"X{i}_*"))
    if not matches:
        raise FileNotFoundError(f"Aucun dossier trouvé pour X{i} dans {BASE_DIR}")
    if len(matches) > 1:
        print(f"Attention: plusieurs dossiers pour X{i}, je prends le premier:")
        for m in matches:
            print("  ", m)
    run_dirs.append(matches[0])

dfs = []

for d in run_dirs:
    prob_path = d / "probabilities.csv"
    sub_path = d / "submission.csv"

    if prob_path.exists():
        df = pd.read_csv(prob_path)
        if "proba_1" not in df.columns:
            raise ValueError(f"{prob_path} ne contient pas de colonne proba_1")
        tmp = df[["ID", "proba_1"]].copy()
        tmp = tmp.rename(columns={"proba_1": d.name})
        print(f"Using probabilities: {prob_path}")

    elif sub_path.exists():
        df = pd.read_csv(sub_path)
        if "Prediction" not in df.columns:
            raise ValueError(f"{sub_path} ne contient pas de colonne Prediction")
        tmp = df[["ID", "Prediction"]].copy()
        tmp = tmp.rename(columns={"Prediction": d.name})
        print(f"Using hard labels only: {sub_path}")

    else:
        raise FileNotFoundError(f"Ni probabilities.csv ni submission.csv dans {d}")

    dfs.append(tmp)

ens = dfs[0]
for df in dfs[1:]:
    ens = ens.merge(df, on="ID", how="inner")

pred_cols = [c for c in ens.columns if c != "ID"]
ens["proba_1_mean"] = ens[pred_cols].mean(axis=1)
ens["Prediction"] = (ens["proba_1_mean"] >= 0.5).astype(int)

out_probs = BASE_DIR / f"{OUT_NAME}_probabilities.csv"
out_sub = BASE_DIR / f"{OUT_NAME}_submission.csv"

ens.to_csv(out_probs, index=False)
ens[["ID", "Prediction"]].to_csv(out_sub, index=False)

print()
print("Models used:")
for c in pred_cols:
    print(" -", c)

print()
print("Saved probabilities:", out_probs)
print("Saved submission:", out_sub)