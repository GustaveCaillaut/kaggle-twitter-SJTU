"""
pipeline.py — orchestration of stages P0 .. P6
==============================================
P0  reconstruct users, build features, GroupKFold            (always)
P1  gradient boosting on profile/behaviour metadata
P2  text done right (TF-IDF char+word LogReg, opt. CamemBERT)
P3  stacking: text out-of-fold proba fed into the tabular model
P4  per-user consistency (average proba over a user's tweets)
P5  implicit-network features from the quoted user
P6  ensembling of P1/P2/P3 + per-user smoothing

`--up-to PX` runs every stage up to and including PX. CV is always grouped by
the reconstructed user so the reported accuracy tracks the Kaggle score.
Final models are trained on the full data and saved for reuse.
"""
from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd

from . import features as F
from . import ml


STAGES = ["P0", "P1", "P2", "P3", "P4", "P5", "P6"]


def _stage_num(s: str) -> int:
    return STAGES.index(s.upper())


# ----------------------------------------------------------------------------
# source one-hot helper
# ----------------------------------------------------------------------------
def _fit_source_vocab(df, top=12):
    vc = df["source_name"].value_counts()
    return list(vc.index[:top])


def _apply_source_vocab(df, vocab):
    cols = {}
    for name in vocab:
        cols[f"src={name}"] = (df["source_name"] == name).astype(np.int8).values
    return pd.DataFrame(cols, index=df.index)


def _per_user_smooth(proba, user_key):
    """Replace each row's proba by the mean proba over its user's rows."""
    s = pd.Series(proba)
    return s.groupby(pd.Series(np.asarray(user_key)).values).transform("mean").values


def _as_float_array(x, n=None):
    """Robust conversion of optional probability vectors for CSV export."""
    if x is None:
        if n is None:
            return None
        return np.full(n, np.nan, dtype=float)
    return np.asarray(x, dtype=float)


def _prediction_from_proba(p, threshold):
    return (np.asarray(p, dtype=float) > float(threshold)).astype(int)


class Pipeline:
    def __init__(self, model_dir, n_splits=5, seed=42, use_camembert=False,
                 fusion="stack", emb_dim=200, emb_method="auto",
                 camembert_model="camembert-base", user_agg=False,
                 tune=False, tune_iters=12, user_weight=False,
                 calibrate=False, verbose=True):
        self.tune = tune              # hyperparameter search for the tabular model
        self.tune_iters = tune_iters
        self.tab_params = {}          # best params found (or empty = defaults)
        self.user_weight = user_weight  # weight tweets by 1/ntweets (users equal)
        self.calibrate = calibrate    # pick decision threshold from OOF
        self.sample_w = None
        self.threshold = 0.5
        self.user_agg = user_agg      # add per-user aggregated features
        self.model_dir = model_dir
        self.n_splits = n_splits
        self.seed = seed
        self.use_camembert = use_camembert
        self.fusion = fusion          # "stack" (Model 1) or "early" (Model 2)
        self.emb_dim = emb_dim        # text embedding size for early fusion
        self.emb_method = emb_method  # "auto"/"svd"/"camembert" embedder
        self.camembert_model = camembert_model
        self.verbose = verbose
        self.bundle = {}
        os.makedirs(model_dir, exist_ok=True)

    def log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def _sw(self, idx):
        """Sliced sample weights for a fold/subset, or None."""
        return None if self.sample_w is None else self.sample_w[idx]

    # ------------------------------------------------------ hyperparam search
    def _tune_tabular(self, X, y):
        """Random search over LightGBM/HGB params under the grouped CV.

        Returns (best_params, best_oof, best_acc). Skipped (returns defaults)
        when no gradient-boosting backend is available.
        """
        import random
        if not (ml._HAS_LGBM or ml._HAS_SK):
            self.log("[tune] no gradient-boosting backend -> skipping")
            return {}, None, None
        grid = {
            "n_estimators": [400, 600, 800, 1200],
            "learning_rate": [0.02, 0.03, 0.05, 0.08],
            "num_leaves": [31, 63, 127, 255],
            "min_child_samples": [20, 50, 100, 200],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_lambda": [0.0, 1.0, 5.0, 10.0],
        }
        rng = random.Random(self.seed)
        seen, trials = set(), []
        # always include the current default as a baseline candidate
        trials.append({"n_estimators": 600, "learning_rate": 0.05,
                       "num_leaves": 63, "min_child_samples": 20,
                       "subsample": 0.8, "colsample_bytree": 0.8,
                       "reg_lambda": 1.0})
        while len(trials) < self.tune_iters:
            ps = {k: rng.choice(v) for k, v in grid.items()}
            key = tuple(sorted(ps.items()))
            if key not in seen:
                seen.add(key); trials.append(ps)
        best, best_oof, best_acc = None, None, -1.0
        for i, ps in enumerate(trials, 1):
            oof = self._oof(
                lambda tr, va, ps=ps: ml.TabularModel(seed=self.seed, **ps)
                .fit(X[tr], y[tr], sample_weight=self._sw(tr))
                .predict_proba(X[va]), len(y))
            acc = ml.accuracy(y, (oof > 0.5).astype(int))
            self.log(f"[tune {i}/{len(trials)}] acc={acc:.4f}  {ps}")
            if acc > best_acc:
                best, best_oof, best_acc = ps, oof, acc
        self.log(f"[tune] best acc={best_acc:.4f}  params={best}")
        return best, best_oof, best_acc

    # --------------------------------------------------------- embed cache
    def _cached_camembert(self, texts, tag):
        """Compute frozen CamemBERT embeddings once; reuse from RAM then disk.

        The same vectors are needed for the CV folds and the final fit (and on
        re-runs), so we persist them to <model_dir>/emb_<tag>.npy keyed by the
        model name + corpus fingerprint. This avoids redoing the expensive
        transformer forward pass several times.
        """
        import hashlib
        key = (f"{self.camembert_model}|{len(texts)}|"
               + hashlib.md5(("".join(texts[:50]) + "|" + "".join(texts[-50:])
                              + str(len(texts))).encode()).hexdigest()[:12])
        mem = getattr(self, "_emb_mem", {})
        if mem.get(tag, (None, None))[0] == key:
            return mem[tag][1]
        npy = os.path.join(self.model_dir, f"emb_{tag}.npy")
        meta = os.path.join(self.model_dir, f"emb_{tag}.json")
        if os.path.exists(npy) and os.path.exists(meta):
            if json.load(open(meta)).get("key") == key:
                self.log(f"[emb] reuse cached embeddings -> {npy}")
                E = np.load(npy)
                mem[tag] = (key, E); self._emb_mem = mem
                return E
        self.log(f"[emb] computing {self.camembert_model} embeddings "
                 f"for {len(texts)} texts (one pass) ...")
        E = ml.TextEmbedder(method="camembert",
                            model_name=self.camembert_model).fit_transform(texts)
        np.save(npy, E)
        json.dump({"key": key, "shape": list(E.shape)}, open(meta, "w"))
        mem[tag] = (key, E); self._emb_mem = mem
        self.log(f"[emb] cached embeddings {E.shape} -> {npy}")
        return E

    # ------------------------------------------------------------------ CV
    def _oof(self, fit_predict, n):
        """Run grouped CV, return out-of-fold proba via supplied closure."""
        oof = np.zeros(n)
        for tr, va in ml.group_kfold_indices(self.groups, self.n_splits, self.seed):
            oof[va] = fit_predict(tr, va)
        return oof

    # --------------------------------------------------------------- driver
    def run(self, train_path, up_to="P3", limit=None, label_path=None):
        target = _stage_num(up_to)
        use_net = target >= _stage_num("P5")

        # ---- P0 ------------------------------------------------------------
        self.log(f"[P0] backends: {ml.backend_report()}")
        self.log(f"[P0] loading features from {train_path} ...")
        df = F.load_features(train_path, label_path=label_path, limit=limit, verbose=self.verbose)
        y = df["label"].values.astype(int)
        self.groups = df["user_key"].values

        if self.user_weight:
            ntw = df.groupby("user_key")["challenge_id"].transform("count").values
            self.sample_w = (1.0 / ntw).astype(np.float64)

        if self.user_agg:
            df = pd.concat([df, F.add_user_aggregates(df)], axis=1)

        self.source_vocab = _fit_source_vocab(df)
        src_oh = _apply_source_vocab(df, self.source_vocab)

        base_cols = [c for c in F.feature_columns(df) if not c.startswith("q_")]
        net_cols = [c for c in F.feature_columns(df) if c.startswith("q_")]
        meta_cols = base_cols + (net_cols if use_net else [])
        self.meta_cols = meta_cols
        self.use_net = use_net

        Xmeta = np.hstack([df[meta_cols].fillna(0.0).values, src_oh.values]).astype(np.float32)
        texts = df["text_plus_desc"].fillna("").tolist()
        self.feature_names = meta_cols + list(src_oh.columns)
        self.log(f"[P0] {len(df)} tweets | {Xmeta.shape[1]} tabular features | "
                 f"network {'ON' if use_net else 'off'} | "
                 f"user-agg {'ON' if self.user_agg else 'off'}")

        results = {}        # stage -> accuracy
        maj = max(np.mean(y), 1 - np.mean(y))
        results["P0 (majority baseline)"] = maj
        self.log(f"[P0] majority-class baseline = {maj:.4f}")

        oof_tab = oof_txt = oof_stack = None

        # ---- P1 : tabular metadata ----------------------------------------
        if target >= 1:
            if self.tune:
                self.log(f"[P1] tuning tabular model ({self.tune_iters} trials) ...")
                best, oof_tab, acc = self._tune_tabular(Xmeta, y)
                if best is not None:
                    self.tab_params = best
            if not self.tune or oof_tab is None:
                def fp(tr, va):
                    m = ml.TabularModel(seed=self.seed, **self.tab_params).fit(
                        Xmeta[tr], y[tr], sample_weight=self._sw(tr))
                    return m.predict_proba(Xmeta[va])
                oof_tab = self._oof(fp, len(y))
            acc = ml.accuracy(y, (oof_tab > 0.5).astype(int))
            results["P1 tabular(meta)" + (" tuned" if self.tune else "")] = acc
            self.log(f"[P1] grouped-CV accuracy = {acc:.4f}")

        # ---- P2 : text ----------------------------------------------------
        if target >= 2:
            def fp(tr, va):
                m = ml.TextModel(seed=self.seed).fit([texts[i] for i in tr], y[tr])
                return m.predict_proba([texts[i] for i in va])
            oof_txt = self._oof(fp, len(y))
            acc = ml.accuracy(y, (oof_txt > 0.5).astype(int))
            results["P2 text(tfidf)"] = acc
            self.log(f"[P2] grouped-CV accuracy = {acc:.4f}")
            if self.use_camembert and ml._HAS_TORCH:
                def fpc(tr, va):
                    m = ml.CamembertModel(seed=self.seed).fit(
                        [texts[i] for i in tr], y[tr])
                    return m.predict_proba([texts[i] for i in va])
                oof_cam = self._oof(fpc, len(y))
                acc_c = ml.accuracy(y, (oof_cam > 0.5).astype(int))
                results["P2 text(camembert)"] = acc_c
                self.log(f"[P2] CamemBERT grouped-CV accuracy = {acc_c:.4f}")
                if acc_c > acc:
                    oof_txt = oof_cam

        # ---- P3 : fusion of text + metadata -------------------------------
        if target >= 3 and self.fusion == "early":
            # Model 2: dense text embedding concatenated to the meta features,
            # a single model sees both.
            if self.emb_method == "camembert":
                # frozen pretrained function -> compute embeddings ONCE for all
                # texts (no leakage), cache them, reuse slices across folds AND
                # for the final fit (and reruns).
                E_all = self._cached_camembert(texts, "train")
                label = f"camembert[{E_all.shape[1]}]"
                def fp(tr, va):
                    Xtr = np.hstack([Xmeta[tr], E_all[tr]]).astype(np.float32)
                    Xva = np.hstack([Xmeta[va], E_all[va]]).astype(np.float32)
                    m = ml.TabularModel(seed=self.seed, **self.tab_params).fit(
                        Xtr, y[tr], sample_weight=self._sw(tr))
                    return m.predict_proba(Xva)
            else:
                # SVD/hashing: must be fit on the train fold only.
                label = f"text[{self.emb_dim}]"
                def fp(tr, va):
                    emb = ml.TextEmbedder(dim=self.emb_dim, seed=self.seed,
                                          method=self.emb_method)
                    Etr = emb.fit_transform([texts[i] for i in tr])
                    Eva = emb.transform([texts[i] for i in va])
                    Xtr = np.hstack([Xmeta[tr], Etr]).astype(np.float32)
                    Xva = np.hstack([Xmeta[va], Eva]).astype(np.float32)
                    m = ml.TabularModel(seed=self.seed, **self.tab_params).fit(
                        Xtr, y[tr], sample_weight=self._sw(tr))
                    return m.predict_proba(Xva)
            oof_stack = self._oof(fp, len(y))
            acc = ml.accuracy(y, (oof_stack > 0.5).astype(int))
            results[f"P3 early-fusion(meta+{label})"] = acc
            self.log(f"[P3] early-fusion grouped-CV accuracy = {acc:.4f}")
        elif target >= 3 and oof_txt is not None:
            # Model 1: stacking — text OOF proba as one extra feature.
            Xstk = np.hstack([Xmeta, oof_txt.reshape(-1, 1)]).astype(np.float32)
            def fp(tr, va):
                m = ml.TabularModel(seed=self.seed, **self.tab_params).fit(
                    Xstk[tr], y[tr], sample_weight=self._sw(tr))
                return m.predict_proba(Xstk[va])
            oof_stack = self._oof(fp, len(y))
            acc = ml.accuracy(y, (oof_stack > 0.5).astype(int))
            results["P3 stack(meta+text)"] = acc
            self.log(f"[P3] grouped-CV accuracy = {acc:.4f}")

        # ---- choose current-best OOF -------------------------------------
        cand = {"tab": oof_tab, "text": oof_txt, "stack": oof_stack}
        cand = {k: v for k, v in cand.items() if v is not None}
        final_kind = max(cand, key=lambda k: ml.accuracy(y, (cand[k] > 0.5).astype(int)))
        final_oof = cand[final_kind]

        # ---- P6 : ensemble ------------------------------------------------
        if target >= 6 and len(cand) >= 2:
            ens = np.mean(np.vstack(list(cand.values())), axis=0)
            acc = ml.accuracy(y, (ens > 0.5).astype(int))
            results["P6 ensemble(mean)"] = acc
            self.log(f"[P6] ensemble grouped-CV accuracy = {acc:.4f}")
            if acc >= ml.accuracy(y, (final_oof > 0.5).astype(int)):
                final_kind, final_oof = "ensemble", ens

        # ---- P4 : per-user smoothing (applied last) -----------------------
        use_peruser = target >= 4
        deploy_oof = final_oof
        if use_peruser:
            deploy_oof = _per_user_smooth(final_oof, self.groups)
            acc = ml.accuracy(y, (deploy_oof > 0.5).astype(int))
            results[f"P4 per-user({final_kind})"] = acc
            self.log(f"[P4] per-user grouped-CV accuracy = {acc:.4f}")

        # ---- threshold calibration on OOF (honest, no leakage) ------------
        if self.calibrate:
            grid = np.linspace(0.30, 0.70, 81)
            accs = [ml.accuracy(y, (deploy_oof > th).astype(int)) for th in grid]
            self.threshold = float(grid[int(np.argmax(accs))])
            results["calibrated threshold"] = max(accs)
            self.log(f"[cal] best threshold = {self.threshold:.3f} "
                     f"(acc {max(accs):.4f} vs 0.5 -> "
                     f"{ml.accuracy(y, (deploy_oof > 0.5).astype(int)):.4f})")

        # ---- save OOF probabilities before final training ----------------
        self._save_oof_outputs(df, y, cand, final_kind, final_oof, deploy_oof, results, use_peruser)

        # ---- train FINAL models on all data & persist --------------------
        self.log("[*] training final models on full data ...")
        self._fit_final(Xmeta, texts, y, oof_txt, target, final_kind, use_peruser)

        self.cv_results = results
        self._print_summary(results)
        return results

    # ----------------------------------------------------------- exports
    def _save_oof_outputs(self, df, y, cand, final_kind, final_oof, deploy_oof, results, use_peruser):
        """Save all train OOF probabilities needed for diagnostics/blending.

        oof_predictions.csv is deliberately verbose: it contains each available
        model component (tab/text/stack), the selected raw final OOF probability,
        the deployed probability after optional per-user smoothing, and both the
        0.5 and calibrated-threshold predictions.
        """
        n = len(y)
        out = pd.DataFrame({
            "ID": df["challenge_id"].values,
            "user_key": df["user_key"].values,
            "y_true": np.asarray(y, dtype=int),
        })

        for name in ["tab", "text", "stack"]:
            if name in cand and cand[name] is not None:
                out[f"proba_{name}"] = _as_float_array(cand[name], n)

        out["final_kind"] = final_kind
        out["proba_final_raw"] = _as_float_array(final_oof, n)
        out["proba_final_deploy"] = _as_float_array(deploy_oof, n)
        out["Prediction_05"] = _prediction_from_proba(deploy_oof, 0.5)
        out["Prediction_threshold"] = _prediction_from_proba(deploy_oof, self.threshold)

        oof_path = os.path.join(self.model_dir, "oof_predictions.csv")
        out.to_csv(oof_path, index=False)

        # User-level view: useful to see whether smoothing changes many rows.
        user = out.groupby("user_key", as_index=False).agg(
            n_tweets=("ID", "count"),
            y_true=("y_true", "first"),
            proba_final_deploy_mean=("proba_final_deploy", "mean"),
            proba_final_deploy_std=("proba_final_deploy", "std"),
        )
        user["Prediction_threshold"] = _prediction_from_proba(
            user["proba_final_deploy_mean"].values, self.threshold)
        user_path = os.path.join(self.model_dir, "oof_user_predictions.csv")
        user.to_csv(user_path, index=False)

        with open(os.path.join(self.model_dir, "cv_results.json"), "w") as fh:
            json.dump({
                "results": {k: float(v) for k, v in results.items()},
                "threshold": float(self.threshold),
                "final_kind": final_kind,
                "use_peruser": bool(use_peruser),
                "oof_predictions": oof_path,
                "oof_user_predictions": user_path,
            }, fh, indent=2)

        self.log(f"[*] saved OOF probabilities -> {oof_path}")
        self.log(f"[*] saved OOF user probabilities -> {user_path}")

    # ----------------------------------------------------------- final fit
    def _fit_final(self, Xmeta, texts, y, oof_txt, target, final_kind, use_peruser):
        b = {"stage": STAGES[target], "final_kind": final_kind,
             "use_peruser": bool(use_peruser), "use_net": self.use_net,
             "fusion": self.fusion, "emb_dim": self.emb_dim,
             "user_agg": bool(self.user_agg),
             "user_weight": bool(self.user_weight), "threshold": self.threshold,
             "meta_cols": self.meta_cols, "source_vocab": self.source_vocab,
             "feature_names": self.feature_names}

        if target >= 1 or final_kind in ("tab", "stack", "ensemble"):
            tab = ml.TabularModel(seed=self.seed, **self.tab_params).fit(
                Xmeta, y, sample_weight=self.sample_w)
            tab.save(os.path.join(self.model_dir, "tabular.pkl"))
            b["has_tabular"] = True

        if target >= 2 or final_kind in ("text", "stack", "ensemble"):
            txt = ml.TextModel(seed=self.seed).fit(texts, y)
            txt.save(os.path.join(self.model_dir, "text.pkl"))
            b["has_text"] = True

        if target >= 3:
            if self.fusion == "early":
                # Model 2: embedder (on all texts) + fusion model on [meta|emb].
                if self.emb_method == "camembert":
                    E = self._cached_camembert(texts, "train")   # cache hit -> no recompute
                    emb = ml.TextEmbedder(method="camembert",
                                          model_name=self.camembert_model)
                    emb.backend = "camembert"                    # config only, don't load net
                else:
                    emb = ml.TextEmbedder(dim=self.emb_dim, seed=self.seed,
                                          method=self.emb_method)
                    E = emb.fit_transform(texts)
                emb.save(os.path.join(self.model_dir, "embedder.pkl"))
                Xf = np.hstack([Xmeta, E]).astype(np.float32)
                fus = ml.TabularModel(seed=self.seed, **self.tab_params).fit(
                    Xf, y, sample_weight=self.sample_w)
                fus.save(os.path.join(self.model_dir, "fusion.pkl"))
                b["has_fusion"] = True
            elif oof_txt is not None:
                # Model 1: stacker on meta + OOF text proba (no leakage).
                Xstk = np.hstack([Xmeta, oof_txt.reshape(-1, 1)]).astype(np.float32)
                stk = ml.TabularModel(seed=self.seed, **self.tab_params).fit(
                    Xstk, y, sample_weight=self.sample_w)
                stk.save(os.path.join(self.model_dir, "stacker.pkl"))
                b["has_stacker"] = True

        with open(os.path.join(self.model_dir, "bundle.json"), "w") as fh:
            json.dump(b, fh, indent=2)
        self.bundle = b
        self.log(f"[*] saved models + bundle to {self.model_dir}")

    # ------------------------------------------------------------- predict
    def predict(self, test_path, out_path, limit=None, proba_out_path=None):
        """Predict and save both Kaggle labels and full probability outputs.

        Besides the Kaggle submission, this writes a CSV with component
        probabilities and final probabilities before/after per-user smoothing.
        That file is what we will use for blending with our previous models.
        """
        b = self.bundle or json.load(
            open(os.path.join(self.model_dir, "bundle.json")))
        df = F.load_features(test_path, limit=limit, verbose=self.verbose)
        if b.get("user_agg"):
            df = pd.concat([df, F.add_user_aggregates(df)], axis=1)
        src_oh = _apply_source_vocab(df, b["source_vocab"])
        Xmeta = np.hstack([df[b["meta_cols"]].fillna(0.0).values,
                           src_oh.values]).astype(np.float32)
        texts = df["text_plus_desc"].fillna("").tolist()

        probs = {}
        if b.get("has_tabular"):
            probs["tab"] = ml.TabularModel.load(
                os.path.join(self.model_dir, "tabular.pkl")).predict_proba(Xmeta)
        if b.get("has_text"):
            probs["text"] = ml.TextModel.load(
                os.path.join(self.model_dir, "text.pkl")).predict_proba(texts)
        if b.get("has_fusion"):
            E = ml.TextEmbedder.load(
                os.path.join(self.model_dir, "embedder.pkl")).transform(texts)
            Xf = np.hstack([Xmeta, E]).astype(np.float32)
            probs["stack"] = ml.TabularModel.load(
                os.path.join(self.model_dir, "fusion.pkl")).predict_proba(Xf)
        elif b.get("has_stacker") and "text" in probs:
            Xstk = np.hstack([Xmeta, probs["text"].reshape(-1, 1)]).astype(np.float32)
            probs["stack"] = ml.TabularModel.load(
                os.path.join(self.model_dir, "stacker.pkl")).predict_proba(Xstk)

        kind = b["final_kind"]
        if kind == "ensemble":
            final_raw = np.mean(np.vstack(list(probs.values())), axis=0)
        else:
            final_raw = probs.get(kind, probs.get("stack", probs.get("tab",
                       probs.get("text"))))
        if final_raw is None:
            raise RuntimeError("No available probability vector in saved bundle.")

        final = final_raw.copy()
        if b.get("use_peruser"):
            final = _per_user_smooth(final, df["user_key"].values)

        thr = float(b.get("threshold", 0.5))
        sub = pd.DataFrame({"ID": df["challenge_id"],
                            "Prediction": _prediction_from_proba(final, thr)})
        sub.to_csv(out_path, index=False)

        if proba_out_path is None:
            root, ext = os.path.splitext(out_path)
            proba_out_path = root + "_probabilities.csv"

        prob_df = pd.DataFrame({
            "ID": df["challenge_id"].values,
            "user_key": df["user_key"].values,
        })
        for name in ["tab", "text", "stack"]:
            if name in probs and probs[name] is not None:
                prob_df[f"proba_{name}"] = _as_float_array(probs[name], len(df))
        prob_df["final_kind"] = kind
        prob_df["threshold"] = thr
        prob_df["proba_final_raw"] = _as_float_array(final_raw, len(df))
        prob_df["proba_final_deploy"] = _as_float_array(final, len(df))
        prob_df["Prediction_05"] = _prediction_from_proba(final, 0.5)
        prob_df["Prediction"] = _prediction_from_proba(final, thr)
        prob_df.to_csv(proba_out_path, index=False)

        # Also save a copy inside model_dir for reproducibility.
        try:
            model_proba_path = os.path.join(self.model_dir, "test_probabilities.csv")
            prob_df.to_csv(model_proba_path, index=False)
        except Exception:
            model_proba_path = None

        self.log(f"[predict] wrote {len(sub)} rows to {out_path} "
                 f"(final='{kind}', per-user={b.get('use_peruser')}, thr={thr:.3f})")
        self.log(f"[predict] wrote probabilities to {proba_out_path}")
        if model_proba_path:
            self.log(f"[predict] copied probabilities to {model_proba_path}")
        return sub

    # ------------------------------------------------------------- summary
    def _print_summary(self, results):
        self.log("\n==================== CV SUMMARY (grouped by user) "
                 "====================")
        for k, v in results.items():
            self.log(f"  {k:32s} {v:.4f}")
        self.log("=" * 70)
