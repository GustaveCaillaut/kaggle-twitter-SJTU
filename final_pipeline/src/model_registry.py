# -*- coding: utf-8 -*-
"""Central registry for the five models used in the final submission."""

FINAL_WEIGHTS = {
    # Final public/private-selected consensus blend AVG_TOP3_866.
    # It is the average of the three public-0.866 blends:
    #   12: CAMU65 C12_20 C15_10 TX11_05
    #   16: CAMU60 C12_20 C15_10 TX11_10
    #   20: CAMU60 C12_20 C15_10 TX11_05 TX26_05
    "camu": 0.6166666667,
    "c12":  0.2000000000,
    "c15":  0.1000000000,
    "tx11": 0.0666666667,
    "tx26": 0.0166666667,
}

MODEL_REGISTRY = {
    "camu": {
        "family": "transformer",
        "run_id": "CAM_USER_Y11BAL_l256",
        "pretty_name": "CamemBERT user-level, Y11BAL, length 256",
        "output_subdir": "transformers",
    },
    "tx11": {
        "family": "transformer",
        "run_id": "TXLMR_USER_Y11BAL_l256",
        "pretty_name": "Twitter-XLM-R user-level, Y11BAL, length 256",
        "output_subdir": "transformers",
    },
    "tx26": {
        "family": "transformer",
        "run_id": "TXLMR_USER_Y26_l256",
        "pretty_name": "Twitter-XLM-R user-level, Y26, length 256",
        "output_subdir": "transformers",
    },
    "c12": {
        "family": "classical",
        "run_id": "C12_catboost_stack_text",
        "pretty_name": "CatBoost user-level + stacked TF-IDF text probability",
        "output_subdir": "classical",
    },
    "c15": {
        "family": "classical",
        "run_id": "C15_mlp_svd100",
        "pretty_name": "MLP user-level + SVD100 text representation",
        "output_subdir": "classical",
    },
}

DEFAULT_MODEL_ORDER = ["camu", "c12", "c15", "tx11", "tx26"]
