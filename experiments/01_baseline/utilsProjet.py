import os
import joblib
import torch
import pandas as pd
from datetime import datetime


def log_experiment(
    submission_filename,
    model_description,
    cv_accuracy,
    results_csv="model_results.csv",
    model=None,
    save_model=False,
    model_type="sklearn",   # "sklearn" ou "pytorch"
    model_dir="models",
    model_filename=None,
    extra_save_data=None
):
    """
    Log une expérience et sauvegarde optionnellement le modèle.

    Parameters
    ----------
    submission_filename : str
        Nom du fichier de soumission Kaggle.

    model_description : str
        Description rapide du modèle.

    cv_accuracy : float
        Accuracy moyenne.

    model : object
        Modèle sklearn ou pytorch.

    save_model : bool
        Sauvegarder ou non le modèle.

    model_type : str
        "sklearn" ou "pytorch".

    extra_save_data : dict
        Infos supplémentaires à sauvegarder pour PyTorch
        (config, vocab, tokenizer, etc.)
    """

    saved_model_path = None

    # ==========================================================
    # SAUVEGARDE MODELE
    # ==========================================================
    if save_model:

        os.makedirs(model_dir, exist_ok=True)

        if model_filename is None:

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            if model_type == "sklearn":
                ext = "joblib"
            elif model_type == "pytorch":
                ext = "pt"
            else:
                ext = "bin"

            model_filename = f"model_{timestamp}.{ext}"

        saved_model_path = os.path.join(model_dir, model_filename)

        # ---------------- SKLEARN ----------------
        if model_type == "sklearn":

            joblib.dump(model, saved_model_path)

        # ---------------- PYTORCH ----------------
        elif model_type == "pytorch":

            save_dict = {
                "model_state_dict": model.state_dict()
            }

            if extra_save_data is not None:
                save_dict.update(extra_save_data)

            torch.save(save_dict, saved_model_path)

        else:
            raise ValueError(
                f"Unknown model_type: {model_type}"
            )

        print(f"Model saved to {saved_model_path}")

    # ==========================================================
    # LOG CSV
    # ==========================================================
    result_row = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "submission_file": submission_filename,
        "model_description": model_description.strip(),
        "cv_accuracy": cv_accuracy,
        "test_accuracy": None,  # A remplir après soumission Kaggle
        "model_type": model_type,
        "saved_model_path": saved_model_path

    }])

    if os.path.exists(results_csv):

        existing = pd.read_csv(results_csv)

        updated = pd.concat(
            [existing, result_row],
            ignore_index=True
        )

    else:
        updated = result_row

    updated.to_csv(results_csv, index=False)

    print(f"Experiment logged to {results_csv}")