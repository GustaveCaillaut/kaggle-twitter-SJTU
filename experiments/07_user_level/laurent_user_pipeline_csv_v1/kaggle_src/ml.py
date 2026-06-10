"""
ml.py — model backends, cross-validation and persistence
========================================================
Everything here degrades gracefully so the pipeline runs whatever is
installed:

  Tabular model :  LightGBM  ->  sklearn HistGradientBoosting  ->  numpy LogReg
  Text model    :  sklearn TF-IDF + LogisticRegression          ->  numpy hashing LogReg
  CamembERT     :  torch + transformers (optional, P2 only)
  Persistence   :  joblib  ->  pickle

All models expose a common tiny API: .fit(...), .predict_proba(...) -> P(class=1),
.save(path), and a matching classmethod .load(path).
"""
from __future__ import annotations
import os
import re
import pickle
import warnings
import numpy as np

# LightGBM stores default feature names ("Column_0"...) at fit time; we predict
# on plain numpy arrays (columns stay in the same order), so this sklearn
# UserWarning is benign. Silence just that message.
warnings.filterwarnings(
    "ignore", message="X does not have valid feature names")

# ----------------------------------------------------------------------------
# optional-dependency detection
# ----------------------------------------------------------------------------
try:
    import sklearn  # noqa
    _HAS_SK = True
except Exception:
    _HAS_SK = False
try:
    import lightgbm  # noqa
    _HAS_LGBM = True
except Exception:
    _HAS_LGBM = False
try:
    import joblib
    _HAS_JOBLIB = True
except Exception:
    _HAS_JOBLIB = False
try:
    import torch  # noqa
    import transformers  # noqa
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False


def _torch_device():
    """Pick the best torch device: Apple Silicon (MPS) > CUDA > CPU."""
    import torch
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def backend_report() -> str:
    dev = ""
    if _HAS_TORCH:
        try:
            dev = f"  torch_device={_torch_device()}"
        except Exception:
            pass
    return (f"sklearn={_HAS_SK}  lightgbm={_HAS_LGBM}  joblib={_HAS_JOBLIB}  "
            f"torch+transformers={_HAS_TORCH}{dev}")


def _dump(obj, path):
    if _HAS_JOBLIB:
        joblib.dump(obj, path)
    else:
        with open(path, "wb") as fh:
            pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def _load(path):
    if _HAS_JOBLIB:
        return joblib.load(path)
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ============================================================================
# Group K-Fold (avoid same-user leakage) — sklearn or pure-python fallback
# ============================================================================
def group_kfold_indices(groups, n_splits=5, seed=42):
    """Yield (train_idx, val_idx) keeping each group entirely on one side."""
    groups = np.asarray(groups)
    if _HAS_SK:
        from sklearn.model_selection import GroupKFold
        # GroupKFold is deterministic; shuffle groups first for fairness
        uniq = np.unique(groups)
        rng = np.random.RandomState(seed)
        perm = {g: i for i, g in enumerate(rng.permutation(uniq))}
        order = np.array([perm[g] for g in groups])
        gkf = GroupKFold(n_splits=n_splits)
        for tr, va in gkf.split(np.zeros(len(groups)), groups=order):
            yield tr, va
        return
    # ---- fallback: distribute groups round-robin into folds ----------------
    uniq = np.unique(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    assign = np.array([fold_of[g] for g in groups])
    for k in range(n_splits):
        va = np.where(assign == k)[0]
        tr = np.where(assign != k)[0]
        yield tr, va


def accuracy(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean())


# ============================================================================
# numpy fallback: dense standardized L2 logistic regression (Adam)
# ============================================================================
class NumpyLogReg:
    def __init__(self, l2=1e-4, lr=0.05, epochs=300, seed=0):
        self.l2, self.lr, self.epochs, self.seed = l2, lr, epochs, seed

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean_ = X.mean(0)
        self.std_ = X.std(0) + 1e-8
        Xs = (X - self.mean_) / self.std_
        n, d = Xs.shape
        if sample_weight is None:
            sw = np.ones(n)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64)
            sw = sw / sw.sum() * n          # normalise to mean 1
        w = np.zeros(d)
        b = 0.0
        mw, vw = np.zeros(d), np.zeros(d)
        mb = vb = 0.0
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, self.epochs + 1):
            z = Xs @ w + b
            p = 1.0 / (1.0 + np.exp(-z))
            g = (p - y) * sw
            gw = Xs.T @ g / n + self.l2 * w
            gb = g.mean()
            mw = b1 * mw + (1 - b1) * gw
            vw = b2 * vw + (1 - b2) * gw * gw
            mb = b1 * mb + (1 - b1) * gb
            vb = b2 * vb + (1 - b2) * gb * gb
            mwh = mw / (1 - b1 ** t); vwh = vw / (1 - b2 ** t)
            mbh = mb / (1 - b1 ** t); vbh = vb / (1 - b2 ** t)
            w -= self.lr * mwh / (np.sqrt(vwh) + eps)
            b -= self.lr * mbh / (np.sqrt(vbh) + eps)
        self.w_, self.b_ = w, b
        return self

    def predict_proba(self, X):
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        return 1.0 / (1.0 + np.exp(-(Xs @ self.w_ + self.b_)))


# ============================================================================
# numpy fallback: char n-gram hashing TF-IDF + sparse logistic regression
# ============================================================================
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _char_ngrams(text, lo=3, hi=5):
    text = text.lower()
    out = []
    for tok in _WORD_RE.findall(text):
        s = " " + tok + " "
        for n in range(lo, hi + 1):
            for i in range(len(s) - n + 1):
                out.append(s[i:i + n])
    return out


class HashingTfidf:
    def __init__(self, n_features=2 ** 18, lo=3, hi=5):
        self.n_features, self.lo, self.hi = n_features, lo, hi

    def _rows(self, texts):
        for t in texts:
            counts = {}
            for ng in _char_ngrams(t or "", self.lo, self.hi):
                h = (hash(ng) % self.n_features)
                counts[h] = counts.get(h, 0) + 1
            yield counts

    def fit(self, texts):
        df = np.zeros(self.n_features, dtype=np.float64)
        n = 0
        for counts in self._rows(texts):
            n += 1
            for h in counts:
                df[h] += 1
        self.idf_ = np.log((1 + n) / (1 + df)) + 1.0
        return self

    def transform(self, texts):
        indptr = [0]; indices = []; data = []
        for counts in self._rows(texts):
            for h, c in counts.items():
                indices.append(h)
                data.append((1.0 + np.log(c)) * self.idf_[h])  # sublinear tf-idf
            # l2 row-normalise
            start = indptr[-1]
            seg = np.array(data[start:], dtype=np.float64)
            norm = np.sqrt((seg * seg).sum()) or 1.0
            for k in range(start, len(data)):
                data[k] /= norm
            indptr.append(len(data))
        return (np.array(indptr), np.array(indices), np.array(data, dtype=np.float64))

    def fit_transform(self, texts):
        texts = list(texts)
        return self.fit(texts).transform(texts)


class SparseLogReg:
    """L2 logistic regression on CSR (indptr, indices, data)."""
    def __init__(self, n_features, l2=1e-6, lr=3.0, epochs=400):
        self.n_features, self.l2, self.lr, self.epochs = n_features, l2, lr, epochs

    @staticmethod
    def _scores(csr, w, b):
        indptr, indices, data = csr
        contrib = data * w[indices]
        n = len(indptr) - 1
        out = np.zeros(n)
        counts = np.diff(indptr)
        nz = counts > 0
        seg = np.add.reduceat(contrib, indptr[:-1]) if len(contrib) else np.zeros(n)
        out[nz] = seg[nz]
        return out + b

    def fit(self, csr, y):
        indptr, indices, data = csr
        y = np.asarray(y, dtype=np.float64)
        n = len(indptr) - 1
        counts = np.diff(indptr)
        row_of_nnz = np.repeat(np.arange(n), counts)
        w = np.zeros(self.n_features); b = 0.0
        for _ in range(self.epochs):
            z = self._scores((indptr, indices, data), w, b)
            p = 1.0 / (1.0 + np.exp(-z))
            resid = (p - y)                       # per row
            grad_contrib = data * resid[row_of_nnz]
            gw = np.zeros(self.n_features)
            np.add.at(gw, indices, grad_contrib)
            gw = gw / n + self.l2 * w
            gb = resid.mean()
            w -= self.lr * gw
            b -= self.lr * gb
        self.w_, self.b_ = w, b
        return self

    def predict_proba(self, csr):
        return 1.0 / (1.0 + np.exp(-self._scores(csr, self.w_, self.b_)))


# ============================================================================
# Public model wrappers
# ============================================================================
class TabularModel:
    """Gradient boosting if available, else numpy logistic regression."""
    def __init__(self, seed=42, **kw):
        self.seed = seed
        self.params = kw
        self.backend = None
        self.model = None

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        p = self.params
        if _HAS_LGBM:
            from lightgbm import LGBMClassifier
            self.backend = "lightgbm"
            self.model = LGBMClassifier(
                n_estimators=p.get("n_estimators", 600),
                learning_rate=p.get("learning_rate", 0.05),
                num_leaves=p.get("num_leaves", 63),
                min_child_samples=p.get("min_child_samples", 20),
                subsample=p.get("subsample", 0.8), subsample_freq=1,
                colsample_bytree=p.get("colsample_bytree", 0.8),
                reg_lambda=p.get("reg_lambda", 1.0), random_state=self.seed,
                n_jobs=p.get("n_jobs", 4), verbosity=-1,
            )
            self.model.fit(X, y, sample_weight=sample_weight)
        elif _HAS_SK:
            from sklearn.ensemble import HistGradientBoostingClassifier
            self.backend = "hgb"
            self.model = HistGradientBoostingClassifier(
                max_iter=p.get("n_estimators", 500),
                learning_rate=p.get("learning_rate", 0.06),
                max_leaf_nodes=p.get("num_leaves", 31),
                min_samples_leaf=p.get("min_child_samples", 20),
                l2_regularization=p.get("reg_lambda", 0.0),
                random_state=self.seed,
            )
            self.model.fit(X, y, sample_weight=sample_weight)
        else:
            self.backend = "numpy_logreg"
            self.model = NumpyLogReg().fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.backend in ("lightgbm", "hgb"):
            return self.model.predict_proba(X)[:, 1]
        return self.model.predict_proba(X)

    def save(self, path):
        _dump({"backend": self.backend, "model": self.model}, path)

    @classmethod
    def load(cls, path):
        d = _load(path)
        o = cls(); o.backend = d["backend"]; o.model = d["model"]
        return o


class TextModel:
    """TF-IDF (char+word) + logistic regression, or numpy hashing fallback."""
    def __init__(self, seed=42, max_features=200000):
        self.seed = seed
        self.max_features = max_features
        self.backend = None

    def fit(self, texts, y):
        texts = list(texts)
        y = np.asarray(y)
        if _HAS_SK:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import FeatureUnion, Pipeline
            self.backend = "sklearn"
            union = FeatureUnion([
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                         min_df=3, max_features=self.max_features,
                                         sublinear_tf=True)),
                ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                         min_df=3, max_features=self.max_features,
                                         sublinear_tf=True)),
            ])
            self.model = Pipeline([
                ("vec", union),
                ("clf", LogisticRegression(C=2.0, max_iter=1000,
                                           class_weight="balanced")),
            ])
            self.model.fit(texts, y)
        else:
            self.backend = "numpy"
            self.vec = HashingTfidf()
            csr = self.vec.fit_transform(texts)
            self.clf = SparseLogReg(self.vec.n_features).fit(csr, y)
        return self

    def predict_proba(self, texts):
        texts = list(texts)
        if self.backend == "sklearn":
            return self.model.predict_proba(texts)[:, 1]
        return self.clf.predict_proba(self.vec.transform(texts))

    def save(self, path):
        if self.backend == "sklearn":
            _dump({"backend": "sklearn", "model": self.model}, path)
        else:
            _dump({"backend": "numpy", "vec": self.vec, "clf": self.clf}, path)

    @classmethod
    def load(cls, path):
        d = _load(path)
        o = cls(); o.backend = d["backend"]
        if d["backend"] == "sklearn":
            o.model = d["model"]
        else:
            o.vec = d["vec"]; o.clf = d["clf"]
        return o


# ============================================================================
# Dense text EMBEDDING (for early-fusion, Model 2)
# ============================================================================
class DenseHashingTfidf:
    """Numpy fallback: char n-grams hashed into a small DENSE space + idf + L2."""
    def __init__(self, dim=512, lo=3, hi=5):
        self.dim, self.lo, self.hi = dim, lo, hi

    def _counts(self, text):
        c = {}
        for ng in _char_ngrams(text or "", self.lo, self.hi):
            h = hash(ng) % self.dim
            c[h] = c.get(h, 0) + 1
        return c

    def fit(self, texts):
        df = np.zeros(self.dim)
        n = 0
        for t in texts:
            n += 1
            for h in self._counts(t):
                df[h] += 1
        self.idf_ = np.log((1 + n) / (1 + df)) + 1.0
        return self

    def transform(self, texts):
        texts = list(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for h, c in self._counts(t).items():
                out[i, h] = (1.0 + np.log(c)) * self.idf_[h]
            nrm = np.linalg.norm(out[i]) or 1.0
            out[i] /= nrm
        return out

    def fit_transform(self, texts):
        texts = list(texts)
        return self.fit(texts).transform(texts)


class TextEmbedder:
    """Turn text into a dense low-dim vector.

      method="svd"        : TF-IDF(char+word) -> TruncatedSVD(dim)  (LSA)
      method="camembert"  : frozen CamemBERT, mean-pooled hidden states (768 dims)
      method="auto"       : svd if sklearn available, else dense hashing (numpy)

    SVD/hashing are unsupervised; CamemBERT is a fixed pretrained function. In
    both cases no label is used, so embeddings never leak the target. The
    CamemBERT path runs on Apple Silicon (MPS), CUDA, or CPU automatically.
    """
    def __init__(self, dim=200, seed=42, max_features=200000,
                 method="auto", model_name="camembert-base",
                 max_len=128, batch_size=32):
        self.dim, self.seed, self.max_features = dim, seed, max_features
        self.method = method
        self.model_name = model_name
        self.max_len, self.batch_size = max_len, batch_size
        self.backend = None
        self.net = None

    # ---- CamemBERT helpers -------------------------------------------------
    def _ensure_model(self):
        if self.net is None:
            import torch  # noqa
            from transformers import AutoTokenizer, AutoModel
            self.dev = _torch_device()
            self.tok = AutoTokenizer.from_pretrained(self.model_name)
            self.net = AutoModel.from_pretrained(self.model_name).to(self.dev).eval()

    def _embed(self, texts):
        import torch
        self._ensure_model()
        texts = list(texts)
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                chunk = texts[i:i + self.batch_size]
                enc = self.tok(chunk, truncation=True, padding=True,
                               max_length=self.max_len,
                               return_tensors="pt").to(self.dev)
                h = self.net(**enc).last_hidden_state           # (B, T, 768)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (h * mask).sum(1) / mask.sum(1).clamp(min=1)  # mean-pool
                out.append(emb.cpu().numpy())
        return np.vstack(out).astype(np.float32)

    # ---- common API --------------------------------------------------------
    def fit(self, texts):
        texts = list(texts)
        if self.method == "camembert":
            self.backend = "camembert"
            self._ensure_model()                 # nothing to learn (frozen)
            return self
        if self.method in ("svd", "auto") and _HAS_SK:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.decomposition import TruncatedSVD
            from sklearn.pipeline import FeatureUnion
            self.backend = "svd"
            self.vec = FeatureUnion([
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                         min_df=3, max_features=self.max_features,
                                         sublinear_tf=True)),
                ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2),
                                         min_df=3, max_features=self.max_features,
                                         sublinear_tf=True)),
            ])
            X = self.vec.fit_transform(texts)
            self.svd = TruncatedSVD(n_components=self.dim,
                                    random_state=self.seed).fit(X)
        else:
            self.backend = "hash"
            self.hash = DenseHashingTfidf(dim=min(self.dim * 4, 1024)).fit(texts)
        return self

    def transform(self, texts):
        texts = list(texts)
        if self.backend == "camembert":
            return self._embed(texts)
        if self.backend == "svd":
            return self.svd.transform(self.vec.transform(texts)).astype(np.float32)
        return self.hash.transform(texts)

    def fit_transform(self, texts):
        texts = list(texts)
        return self.fit(texts).transform(texts)

    def save(self, path):
        if self.backend == "camembert":
            # don't pickle the 445MB net; store config, reload from HF cache
            _dump({"backend": "camembert", "model_name": self.model_name,
                   "max_len": self.max_len, "batch_size": self.batch_size}, path)
        elif self.backend == "svd":
            _dump({"backend": "svd", "vec": self.vec, "svd": self.svd}, path)
        else:
            _dump({"backend": "hash", "hash": self.hash}, path)

    @classmethod
    def load(cls, path):
        d = _load(path)
        o = cls(); o.backend = d["backend"]
        if d["backend"] == "camembert":
            o.method = "camembert"; o.model_name = d["model_name"]
            o.max_len = d.get("max_len", 128); o.batch_size = d.get("batch_size", 32)
            o.net = None                          # lazy-loaded on first transform
        elif d["backend"] == "svd":
            o.vec = d["vec"]; o.svd = d["svd"]
        else:
            o.hash = d["hash"]
        return o


# ----------------------------------------------------------------------------
# CamemBERT (optional) — only used when explicitly requested AND available
# ----------------------------------------------------------------------------
class CamembertModel:
    def __init__(self, model_name="camembert-base", epochs=2, batch_size=32,
                 lr=2e-5, max_len=128, seed=42):
        if not _HAS_TORCH:
            raise RuntimeError("torch + transformers are required for CamemBERT.")
        self.model_name = model_name
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.max_len, self.seed = max_len, seed

    def fit(self, texts, y):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import (AutoTokenizer,
                                   AutoModelForSequenceClassification)
        torch.manual_seed(self.seed)
        dev = _torch_device()
        self.tok = AutoTokenizer.from_pretrained(self.model_name)
        self.net = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2).to(dev)
        enc = self.tok(list(texts), truncation=True, padding="max_length",
                       max_length=self.max_len, return_tensors="pt")
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"],
                           torch.tensor(np.asarray(y), dtype=torch.long))
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr)
        self.net.train()
        for _ in range(self.epochs):
            for ids, mask, lab in dl:
                opt.zero_grad()
                out = self.net(input_ids=ids.to(dev),
                               attention_mask=mask.to(dev), labels=lab.to(dev))
                out.loss.backward(); opt.step()
        self.dev = dev
        return self

    def predict_proba(self, texts):
        import torch
        self.net.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                chunk = list(texts)[i:i + self.batch_size]
                enc = self.tok(chunk, truncation=True, padding="max_length",
                               max_length=self.max_len, return_tensors="pt").to(self.dev)
                logits = self.net(**enc).logits
                probs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
        return np.concatenate(probs)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.net.save_pretrained(path); self.tok.save_pretrained(path)

    @classmethod
    def load(cls, path):
        from transformers import (AutoTokenizer,
                                   AutoModelForSequenceClassification)
        import torch
        o = cls.__new__(cls)
        o.tok = AutoTokenizer.from_pretrained(path)
        o.net = AutoModelForSequenceClassification.from_pretrained(path)
        o.dev = _torch_device()
        o.net.to(o.dev); o.batch_size = 32; o.max_len = 128
        return o
