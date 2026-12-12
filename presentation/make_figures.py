"""Generate every chart of the presentation, in French and English.

All values are hard-coded: they were read off the original slides
(Presentation_ssh_enjoyers.pdf). Run:

    python make_figures.py

Outputs vector PDFs into figures/fr/ and figures/en/.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent

# --- colour scheme (matches the metropolis deck) --------------------------
GREY = "#7F8487"
RED = "#C0392B"
BLUE = "#2E6DA4"
LIGHT_BLUE = "#9DB8DE"
SLATE = "#23373B"
ORANGE = "#EB811B"
GREEN = "#2E8B57"
TEXT = "#23373B"
TICK = "#6B6B6B"
GRID = "#E6E6E6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": "#9A9A9A",
    "axes.labelcolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TICK,
    "ytick.color": TICK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})

# --- labels -----------------------------------------------------------------
L = {
    "fr": {
        "meta_ylabel": "% des tweets",
        "meta_cats": ["Profil avec URL", "Profil par défaut", "Tweet = réponse"],
        "observer": "Observer",
        "influencer": "Influencer",
        "explo_xlabel": "Accuracy (public)",
        "explo_cats": [
            "LogReg sur texte", "TF-IDF riche\n(public)", "Twitter-XLM-R",
            "CamemBERT-base", "CatBoost (métadonnées)", "Ensemble profond",
            "Meilleur blend\n(tweet-level)",
        ],
        "user_ylabel": "Accuracy (public)",
        "user_cats": [
            "Blend\ntweet-level", "User-level\n(groupe+agrég+poids)",
            "+ lissage", "+ calibration\ndu seuil",
        ],
        "tf_ylabel": "Accuracy OOF",
        "tf_cats": ["CAMU\n(CamemBERT)", "TX11\n(Twitter-XLM-R)",
                    "TX26\n(Twitter-XLM-R)", "CAM\n(tweet seul)"],
        "tf_series": ["brut @0.5", "+ lissage user", "+ calib. seuil"],
        "final_xlabel": "Accuracy",
        "final_cats": [
            "TF-IDF stack", "C12 (CatBoost)", "C09 (LGBM+SVD)",
            "CAMU (CamemBERT)", "TX11 (XLM-R)", "CAMU+C12+C15",
            "Consensus (public)", "Privé (final)",
        ],
        "weights_xlabel": "Poids dans l'ensemble final (%)",
        "conc_ylabel": "Accuracy",
        "conc_cats": [
            "Ancien meilleur\n(tweet-level)", "Pipeline\nuser-level",
            "LGBM+SVD\nuser-level", "CAMU\n(Transformer)",
            "Blend\nCAMU+C12+C15", "Consensus final\n(public)",
        ],
        "private": "privé 0.862 (1er)",
    },
    "en": {
        "meta_ylabel": "% of tweets",
        "meta_cats": ["Profile with URL", "Default profile", "Tweet = reply"],
        "observer": "Observer",
        "influencer": "Influencer",
        "explo_xlabel": "Accuracy (public)",
        "explo_cats": [
            "LogReg on text", "Rich TF-IDF\n(public)", "Twitter-XLM-R",
            "CamemBERT-base", "CatBoost (metadata)", "Deep ensemble",
            "Best blend\n(tweet-level)",
        ],
        "user_ylabel": "Accuracy (public)",
        "user_cats": [
            "Tweet-level\nblend", "User-level\n(group+agg+weights)",
            "+ smoothing", "+ threshold\ncalibration",
        ],
        "tf_ylabel": "OOF accuracy",
        "tf_cats": ["CAMU\n(CamemBERT)", "TX11\n(Twitter-XLM-R)",
                    "TX26\n(Twitter-XLM-R)", "CAM\n(tweet only)"],
        "tf_series": ["raw @0.5", "+ user smoothing", "+ threshold calib."],
        "final_xlabel": "Accuracy",
        "final_cats": [
            "TF-IDF stack", "C12 (CatBoost)", "C09 (LGBM+SVD)",
            "CAMU (CamemBERT)", "TX11 (XLM-R)", "CAMU+C12+C15",
            "Consensus (public)", "Private (final)",
        ],
        "weights_xlabel": "Weight in the final ensemble (%)",
        "conc_ylabel": "Accuracy",
        "conc_cats": [
            "Previous best\n(tweet-level)", "User-level\npipeline",
            "LGBM+SVD\nuser-level", "CAMU\n(Transformer)",
            "Blend\nCAMU+C12+C15", "Final consensus\n(public)",
        ],
        "private": "private 0.862 (1st)",
    },
}


def _save(fig, lang, name):
    out = HERE / "figures" / lang
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def _hbar(ax, values, colors, fmt, offset):
    y = np.arange(len(values))[::-1]
    ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=0.5)
    for yi, v in zip(y, values):
        ax.text(v + offset, yi, fmt.format(v), va="center", ha="left",
                fontsize=7.5, fontweight="bold", color=TEXT)
    ax.grid(axis="y", visible=False)
    return y


def fig_metadata(lang):
    """Slide 2: metadata flags separate Observer vs Influencer."""
    t = L[lang]
    obs = [16, 74, 41]
    inf = [56, 43, 20]
    x = np.arange(3)
    w = 0.36
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    ax.bar(x - w / 2, obs, w, color=LIGHT_BLUE, label=t["observer"])
    ax.bar(x + w / 2, inf, w, color=SLATE, label=t["influencer"])
    for xi, o, i in zip(x, obs, inf):
        ax.text(xi - w / 2, o + 1.5, f"{o}%", ha="center", fontsize=7.5,
                fontweight="bold", color=TEXT)
        ax.text(xi + w / 2, i + 1.5, f"{i}%", ha="center", fontsize=7.5,
                fontweight="bold", color=TEXT)
    ax.set_xticks(x, t["meta_cats"])
    ax.set_ylabel(t["meta_ylabel"])
    ax.set_ylim(0, 84)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=7.5)
    _save(fig, lang, "metadata_signal")


def fig_exploration(lang):
    """Slide 3: exploratory phase, public accuracy plateau."""
    t = L[lang]
    vals = [0.660, 0.740, 0.839, 0.841, 0.841, 0.842, 0.847]
    cols = [GREY, RED, BLUE, BLUE, LIGHT_BLUE, BLUE, ORANGE]
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    ax.axvspan(0.838, 0.855, color=ORANGE, alpha=0.08, lw=0)
    y = _hbar(ax, vals, cols, "{:.3f}", 0.004)
    ax.set_yticks(y, t["explo_cats"], fontsize=7.5)
    ax.set_xlim(0.60, 0.90)
    ax.set_xlabel(t["explo_xlabel"])
    _save(fig, lang, "exploration")


def fig_user_level(lang):
    """Slide 6: effect of the user-level pipeline."""
    t = L[lang]
    vals = [0.847, 0.855, 0.857, 0.858]
    cols = [GREY, BLUE, BLUE, ORANGE]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    ax.bar(x, vals, 0.5, color=cols)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.0004, f"{v:.3f}", ha="center", fontsize=7.5,
                fontweight="bold", color=TEXT)
    ax.set_xticks(x, t["user_cats"], fontsize=7.5)
    ax.set_ylim(0.840, 0.8605)
    ax.set_yticks(np.arange(0.840, 0.8601, 0.0025))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f"))
    ax.set_ylabel(t["user_ylabel"])
    ax.grid(axis="x", visible=False)
    _save(fig, lang, "user_level")


def fig_transformers(lang):
    """Slide 7: Transformers retrained at user level (OOF accuracy)."""
    t = L[lang]
    raw = [0.8539, 0.8521, 0.8520, 0.8497]
    smooth = [0.8580, 0.8555, 0.8566, 0.8531]
    calib = [0.8584, 0.8575, 0.8570, 0.8536]
    x = np.arange(4)
    w = 0.26
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    ax.bar(x - w, raw, w, color=LIGHT_BLUE, label=t["tf_series"][0])
    ax.bar(x, smooth, w, color=BLUE, label=t["tf_series"][1])
    ax.bar(x + w, calib, w, color=ORANGE, label=t["tf_series"][2])
    ax.set_xticks(x, t["tf_cats"], fontsize=7.5)
    ax.set_ylim(0.845, 0.860)
    ax.set_yticks(np.arange(0.846, 0.8601, 0.002))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    ax.set_ylabel(t["tf_ylabel"])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5)
    _save(fig, lang, "transformers_user_level")


def fig_final_models(lang):
    """Slide 9: individual models vs blends vs private score."""
    t = L[lang]
    vals = [0.858, 0.857, 0.860, 0.861, 0.860, 0.865, 0.866, 0.862]
    cols = [BLUE, LIGHT_BLUE, LIGHT_BLUE, SLATE, SLATE, ORANGE, ORANGE, GREEN]
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    y = _hbar(ax, vals, cols, "{:.3f}", 0.0004)
    ax.set_yticks(y, t["final_cats"], fontsize=7.5)
    ax.set_xlim(0.853, 0.870)
    ax.set_xticks(np.arange(0.854, 0.8701, 0.002))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    ax.set_xlabel(t["final_xlabel"])
    _save(fig, lang, "final_models")


def fig_weights(lang):
    """Slide 10: final blend weights."""
    t = L[lang]
    vals = [61.67, 20.00, 10.00, 6.67, 1.67]
    cols = [ORANGE, BLUE, LIGHT_BLUE, SLATE, GREY]
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    y = _hbar(ax, vals, cols, "{:.2f}%", 0.8)
    ax.set_yticks(y, ["CAMU", "C12", "C15", "TX11", "TX26"], fontsize=7.5)
    ax.set_xlim(0, 70)
    ax.set_xlabel(t["weights_xlabel"])
    _save(fig, lang, "final_weights")


def fig_conclusion(lang):
    """Slide 12: progression of the best public score."""
    t = L[lang]
    vals = [0.847, 0.858, 0.860, 0.861, 0.865, 0.866]
    x = np.arange(len(vals))
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    ax.plot(x, vals, color=BLUE, lw=1.8, zorder=2)
    ax.scatter(x[:-1], vals[:-1], s=28, color=SLATE, zorder=3)
    ax.scatter(x[-1], vals[-1], s=70, color=ORANGE, edgecolor=SLATE, lw=0.8,
               zorder=4)
    for xi, v in zip(x, vals):
        last = xi == x[-1]
        dx = -0.12 if xi == 0 else 0
        ax.text(xi + dx, v + 0.0012, f"{v:.3f}", ha="center", fontsize=7.5,
                fontweight="bold", color=ORANGE if last else TEXT)
    ax.scatter([x[-1]], [0.862], s=30, color=GREEN, zorder=3)
    ax.text(x[-1] - 0.2, 0.862 - 0.00055, t["private"], ha="right", fontsize=7,
            fontweight="bold", color=GREEN)
    ax.set_xticks(x, t["conc_cats"], fontsize=6.3)
    ax.set_ylim(0.843, 0.871)
    ax.set_xlim(-0.35, len(vals) - 0.65)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    ax.set_ylabel(t["conc_ylabel"])
    ax.grid(axis="x", visible=False)
    _save(fig, lang, "conclusion_progression")


FIGURES = [fig_metadata, fig_exploration, fig_user_level, fig_transformers,
           fig_final_models, fig_weights, fig_conclusion]


if __name__ == "__main__":
    for lang in ("fr", "en"):
        for f in FIGURES:
            f(lang)
    print("figures written to", HERE / "figures")
