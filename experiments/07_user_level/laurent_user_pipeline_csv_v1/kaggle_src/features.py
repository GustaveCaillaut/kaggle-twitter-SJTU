"""
features.py — Stage P0, version CSV
===================================

Version modifiée pour partir directement des CSV Kaggle déjà preprocessés :

    data/X_train.csv
    data/y_train.csv
    data/X_kaggle.csv

Le code n'a plus besoin des JSONL. Il reconstruit les mêmes familles de features
que le pipeline Laurent original à partir des colonnes plates habituelles
(`user.created_at`, `user.listed_count`, `extended_tweet.full_text`, etc.).

Sorties principales :
  * features metadata numériques ;
  * champs texte `full_text`, `profile_description`, `text_plus_desc` ;
  * `user_key` reconstruit par empreinte MD5 de `user.created_at` + couleurs ;
  * `challenge_id` ;
  * `label` en train, via `y_train.csv`.
"""
from __future__ import annotations

import ast
import hashlib
import html
import json
import math
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd


# Clients considered "automation / scheduling" tools -> broadcaster signal.
AUTOMATION_SOURCES = {
    "TweetDeck", "Hootsuite Inc.", "dlvr.it", "IFTTT", "Buffer",
    "WordPress.com", "Zapier.com", "Sprout Social", "Sprinklr",
    "Twitter Web App",
}
_AUTOMATION_STRICT = {
    "TweetDeck", "Hootsuite Inc.", "dlvr.it", "IFTTT", "Buffer",
    "WordPress.com", "Zapier.com", "Sprout Social", "Sprinklr",
}
_MOBILE = {"Twitter for iPhone", "Twitter for Android", "Twitter for iPad"}

_SRC_RE = re.compile(r">(.*?)<")
_URL_RE = re.compile(r"https?://[^\s'\"<>),]+|www\.[^\s'\"<>),]+", re.I)
_DOMAIN_RE = re.compile(r"https?://([^/\s'\"<>),]+)|www\.([^/\s'\"<>),]+)", re.I)
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF←-⇿⬀-⯿]"
)

_SHORTENERS = {
    "bit.ly", "ow.ly", "buff.ly", "dlvr.it", "cutt.ly", "swll.to", "is.gd",
    "ift.tt", "trib.al", "tinyurl.com", "lnkd.in", "wp.me", "shar.es",
    "zpr.io", "ln.is", "j.mp", "goo.gl", "fb.me", "rebrand.ly", "t.co",
}

_KW_OFFICIAL = re.compile(r"officiel|compte officiel", re.I)
_KW_POLITICAL = re.compile(
    r"député|ministre|maire|président|gouvernement|sénateur|\bélu\b|"
    r"parti |conseiller|candidat", re.I,
)
_KW_MEDIA = re.compile(
    r"actualit|magazine|presse|journal|\bnews\b|radio|média|media|"
    r"rédaction|chaîne|hebdo|quotidien", re.I,
)
_KW_INDIVIDUAL = re.compile(
    r"artiste|écrivain|auteur|\bcoach\b|consultant|avocat|docteur|médecin|"
    r"entrepreneur|freelance|étudiant", re.I,
)

EMPTY = {"", "nan", "none", "null", "[]", "{}", "<na>", "na", "n/a"}

# Colonnes plates utilisées pour reconstruire user_key.
# Dans le JSON original elles étaient sous rec["user"]. Ici on prend les colonnes user.*.
_FP_COLS = [
    ["user.created_at", "user_created_at", "account_created_at"],
    ["user.profile_link_color", "profile_link_color"],
    ["user.profile_sidebar_fill_color", "profile_sidebar_fill_color"],
    ["user.profile_text_color", "profile_text_color"],
    ["user.profile_background_color", "profile_background_color"],
]


def _clean_obj_series(s: pd.Series) -> pd.Series:
    return s.astype("object").where(s.notna(), "").astype(str)


def _normal_empty(s: pd.Series) -> pd.Series:
    out = _clean_obj_series(s).str.strip()
    return out.mask(out.str.lower().isin(EMPTY), "").fillna("")


def _pick(df: pd.DataFrame, candidates: list[str], default="") -> pd.Series:
    for c in candidates:
        if c in df.columns:
            return df[c]
    return pd.Series([default] * len(df), index=df.index)


def _pick_text(df: pd.DataFrame, candidates: list[str], default="") -> pd.Series:
    return _normal_empty(_pick(df, candidates, default=default))


def _pick_num(df: pd.DataFrame, candidates: list[str], default=0.0) -> pd.Series:
    s = _pick(df, candidates, default=default)
    return pd.to_numeric(s, errors="coerce").fillna(default).astype(float)


def _parse_bool_value(x) -> float:
    if pd.isna(x):
        return 0.0
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        if pd.isna(x):
            return 0.0
        return float(x != 0)
    s = str(x).strip().lower()
    if s in {"true", "t", "1", "yes", "y", "oui"}:
        return 1.0
    if s in {"false", "f", "0", "no", "n", "non", "", "nan", "none", "null"}:
        return 0.0
    return float(bool(s))


def _pick_bool(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    return _pick(df, candidates, default="").map(_parse_bool_value).astype(int)


def _nonempty(s: pd.Series) -> pd.Series:
    return _normal_empty(s).str.len().gt(0)


def _source_name(src: str) -> str:
    if src is None or (isinstance(src, float) and pd.isna(src)):
        return "unknown"
    src = html.unescape(str(src)).strip()
    if not src or src.lower() in EMPTY:
        return "unknown"
    m = _SRC_RE.search(src)
    return (m.group(1) if m else re.sub(r"<.*?>", " ", src)).strip() or "unknown"


def _count_emoji(s: str) -> int:
    return len(_EMOJI_RE.findall(s or ""))


def _parse_date_series(s: pd.Series) -> pd.Series:
    raw = _normal_empty(s)
    # Twitter format first, then pandas fallback.
    dt = pd.to_datetime(raw, format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
    fb = pd.to_datetime(raw, errors="coerce", utc=True)
    return dt.fillna(fb)


def _coalesce_text(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    out = pd.Series([""] * len(df), index=df.index, dtype="object")
    for c in candidates:
        if c not in df.columns:
            continue
        s = _normal_empty(df[c])
        mask = out.str.len().eq(0) & s.str.len().gt(0)
        out.loc[mask] = s.loc[mask]
    return out.fillna("").astype(str)


def _safe_listlike_count_value(x, item_patterns: tuple[str, ...] = ("{",)) -> int:
    """Approximate count for flat CSV columns that contain list/dict strings."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return 0
    if isinstance(x, (list, tuple, set)):
        return len(x)
    s = str(x).strip()
    if not s or s.lower() in EMPTY:
        return 0
    # Try literal_eval for strings like "[{'text': ...}, ...]".
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, (list, tuple, set)):
                return len(obj)
        except Exception:
            pass
    # Try JSON.
    if s.startswith("["):
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                return len(obj)
        except Exception:
            pass
    # Heuristic fallback.
    counts = [len(re.findall(pat, s)) for pat in item_patterns]
    return max(counts) if counts else int(bool(s))


def _listlike_count_series(s: pd.Series, item_patterns=("{",)) -> pd.Series:
    return s.map(lambda x: _safe_listlike_count_value(x, item_patterns)).astype(float)


def _extract_domains_value(x: str) -> list[str]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    s = html.unescape(str(x))
    if not s or s.strip().lower() in EMPTY:
        return []
    domains = []
    for m in _DOMAIN_RE.finditer(s):
        d = (m.group(1) or m.group(2) or "").lower()
        d = d.split("@")[ -1].split(":")[0]
        d = re.sub(r"^www\.", "", d)
        if d and d not in EMPTY:
            domains.append(d)
    return domains


def _combine_columns_as_blob(df: pd.DataFrame, candidates: list[str], extra: pd.Series | None = None) -> pd.Series:
    blob = pd.Series([""] * len(df), index=df.index, dtype="object")
    for c in candidates:
        if c in df.columns:
            blob = blob + " " + _normal_empty(df[c])
    if extra is not None:
        blob = blob + " " + _normal_empty(extra)
    return blob


def _user_fingerprint_from_flat(df: pd.DataFrame) -> pd.Series:
    pieces = []
    for cand in _FP_COLS:
        pieces.append(_pick_text(df, cand))
    raw = pieces[0]
    for p in pieces[1:]:
        raw = raw + "|" + p

    # If absolutely all fingerprint fields are missing for a row, make it unique.
    # This avoids collapsing the entire dataset into one fake user if a CSV lacks
    # the profile color/account-created columns.
    all_missing = raw.str.replace("|", "", regex=False).str.len().eq(0)
    if all_missing.any():
        cid = _pick_text(df, ["challenge_id", "ID", "id", "tweet_id", "id_str"])
        raw.loc[all_missing] = "missing_fp|" + cid.loc[all_missing].astype(str)

    return raw.map(lambda x: hashlib.md5(str(x).encode("utf-8")).hexdigest()[:16])


def _find_label_column(y_df: pd.DataFrame) -> str:
    for c in ["label", "Label", "target", "Target", "y", "Y", "class", "Class", "Prediction", "prediction"]:
        if c in y_df.columns:
            return c
    non_id = [c for c in y_df.columns if c.lower() not in {"id", "challenge_id"}]
    if len(non_id) == 1:
        return non_id[0]
    return y_df.columns[-1]


def _attach_labels(feat: pd.DataFrame, raw: pd.DataFrame, path: str, label_path: str | None) -> pd.DataFrame:
    if "label" in raw.columns:
        feat["label"] = pd.to_numeric(raw["label"], errors="coerce").astype(int).values
        return feat

    if label_path is None:
        p = Path(path)
        if p.name.lower() == "x_train.csv":
            cand = p.with_name("y_train.csv")
            if cand.exists():
                label_path = str(cand)

    if label_path is None:
        return feat

    y_df = pd.read_csv(label_path, low_memory=False)
    label_col = _find_label_column(y_df)

    if "challenge_id" in feat.columns and "challenge_id" in y_df.columns:
        # challenge_id may be read as int in y_train.csv and as str/object in X_train.csv.
        # Merge on a normalized string key to avoid dtype mismatch.
        left = feat[["challenge_id"]].copy()
        right = y_df[["challenge_id", label_col]].copy()
        left["__cid_key"] = left["challenge_id"].astype(str).str.strip()
        right["__cid_key"] = right["challenge_id"].astype(str).str.strip()
        tmp = left[["__cid_key"]].merge(
            right[["__cid_key", label_col]], on="__cid_key", how="left"
        )
        if tmp[label_col].isna().any():
            raise ValueError("Some X_train challenge_id values did not match y_train.csv.")
        feat["label"] = pd.to_numeric(tmp[label_col], errors="coerce").astype(int).values
    else:
        if len(y_df) != len(feat):
            raise ValueError(f"len(y_train)={len(y_df)} != len(X_train)={len(feat)} and no challenge_id join possible.")
        feat["label"] = pd.to_numeric(y_df[label_col], errors="coerce").astype(int).values
    return feat


def extract_csv_features(raw: pd.DataFrame, *, label_path: str | None = None, path: str = "") -> pd.DataFrame:
    """Build Laurent-style flat features from preprocessed Kaggle CSV columns."""
    df = raw.copy()
    f: dict[str, pd.Series] = {}

    # ---- text fields --------------------------------------------------------
    full_text = _coalesce_text(df, [
        "extended_tweet.full_text", "extended_tweet_full_text",
        "full_text", "expanded_text", "text", "tweet_text",
    ])
    desc = _coalesce_text(df, [
        "user.description", "user_description", "profile_description",
        "description", "bio",
    ])

    # ---- author profile metadata ------------------------------------------
    listed = _pick_num(df, ["user.listed_count", "user_listed_count", "listed_count"])
    statuses = _pick_num(df, ["user.statuses_count", "user_statuses_count", "statuses_count"])
    favs = _pick_num(df, ["user.favourites_count", "user_favourites_count", "favourites_count", "favorites_count"])

    f["listed_count"] = listed
    f["statuses_count"] = statuses
    f["favourites_count"] = favs
    f["log_listed"] = np.log1p(listed.clip(lower=0))
    f["log_statuses"] = np.log1p(statuses.clip(lower=0))
    f["log_favourites"] = np.log1p(favs.clip(lower=0))

    user_created = _parse_date_series(_pick_text(df, ["user.created_at", "user_created_at", "account_created_at"]))
    tweet_created = _parse_date_series(_pick_text(df, ["created_at", "tweet_created_at"]))
    age_days = ((tweet_created - user_created).dt.total_seconds() / 86400.0).astype(float)
    age_days = age_days.where(age_days >= 0, np.nan)
    f["account_age_days"] = age_days
    f["statuses_per_day"] = statuses / age_days.replace(0, np.nan)
    f["favourites_per_day"] = favs / age_days.replace(0, np.nan)
    f["listed_per_1k_statuses"] = listed / (statuses / 1000.0).replace(0, np.nan)

    user_url = _pick_text(df, ["user.url", "user_url", "url", "profile_url"])
    location = _pick_text(df, ["user.location", "user_location", "location"])
    f["has_url"] = user_url.str.len().gt(0).astype(int)
    f["has_description"] = desc.str.strip().str.len().gt(0).astype(int)
    f["desc_len"] = desc.str.len()
    f["desc_words"] = desc.str.split().str.len().fillna(0)
    f["desc_emoji"] = desc.map(_count_emoji)
    f["desc_has_mention"] = desc.str.contains("@", regex=False).fillna(False).astype(int)
    f["desc_has_url"] = desc.str.lower().str.contains(r"http|www\.", regex=True).fillna(False).astype(int)
    f["default_profile"] = _pick_bool(df, ["user.default_profile", "user_default_profile", "default_profile"])
    f["default_profile_image"] = _pick_bool(df, ["user.default_profile_image", "user_default_profile_image", "default_profile_image"])
    f["has_banner"] = _nonempty(_pick(df, ["user.profile_banner_url", "user_profile_banner_url", "profile_banner_url"])).astype(int)
    f["geo_enabled"] = _pick_bool(df, ["user.geo_enabled", "user_geo_enabled", "geo_enabled"])
    f["has_location"] = location.str.strip().str.len().gt(0).astype(int)
    f["protected"] = _pick_bool(df, ["user.protected", "user_protected", "protected"])
    f["uses_bg_image"] = _pick_bool(df, ["user.profile_use_background_image", "user_profile_use_background_image", "profile_use_background_image"])
    f["bg_tile"] = _pick_bool(df, ["user.profile_background_tile", "user_profile_background_tile", "profile_background_tile"])
    f["is_translator"] = _pick_bool(df, ["user.is_translator", "user_is_translator", "is_translator"])

    # ---- tweet behaviour ---------------------------------------------------
    reply_blob = _combine_columns_as_blob(df, [
        "in_reply_to_user_id", "in_reply_to_user_id_str", "in_reply_to_status_id",
        "in_reply_to_status_id_str", "in_reply_to_screen_name",
    ])
    quote_blob = _combine_columns_as_blob(df, [
        "quoted_status_id", "quoted_status_id_str", "quoted_status", "quoted_status.user.id",
    ])
    retweet_blob = _combine_columns_as_blob(df, ["retweeted_status", "retweeted_status.user.id"])
    f["is_reply"] = _nonempty(reply_blob).astype(int)
    f["is_quote"] = (_pick_bool(df, ["is_quote_status"]).astype(bool) | _nonempty(quote_blob)).astype(int)
    f["is_retweet"] = (full_text.str.startswith("RT @") | _nonempty(retweet_blob)).astype(int)
    f["possibly_sensitive"] = _pick_bool(df, ["possibly_sensitive", "possibly_sensitive_appealable"])

    ent_hash = _pick(df, ["entities.hashtags", "extended_tweet.entities.hashtags", "hashtags"], default="")
    ent_url = _pick(df, ["entities.urls", "extended_tweet.entities.urls", "urls"], default="")
    ent_mentions = _pick(df, ["entities.user_mentions", "extended_tweet.entities.user_mentions", "user_mentions"], default="")
    ent_symbols = _pick(df, ["entities.symbols", "symbols"], default="")
    ent_media = _pick(df, ["entities.media", "extended_entities.media", "extended_tweet.entities.media", "extended_tweet.extended_entities.media", "media"], default="")

    n_hash_ent = _listlike_count_series(ent_hash, item_patterns=(r"'text'|\"text\"", r"#\w+", r"{"))
    n_url_ent = _listlike_count_series(ent_url, item_patterns=(r"expanded_url|display_url|\"url\"|'url'", r"https?://", r"{"))
    n_mention_ent = _listlike_count_series(ent_mentions, item_patterns=(r"screen_name|name|id_str", r"@\w+", r"{"))
    n_sym_ent = _listlike_count_series(ent_symbols, item_patterns=(r"'text'|\"text\"", r"{"))
    n_media_ent = _listlike_count_series(ent_media, item_patterns=(r"media_url|type|expanded_url", r"{"))

    f["n_hashtags"] = np.maximum(n_hash_ent, full_text.str.count(r"#\w+").astype(float))
    f["n_urls"] = np.maximum(n_url_ent, full_text.str.count(_URL_RE.pattern).astype(float))
    f["n_mentions"] = np.maximum(n_mention_ent, full_text.str.count(r"@\w+").astype(float))
    f["n_symbols"] = n_sym_ent
    f["n_media"] = n_media_ent
    f["log_retweet_count"] = np.log1p(_pick_num(df, ["retweet_count"]).clip(lower=0))
    f["log_favorite_count"] = np.log1p(_pick_num(df, ["favorite_count", "favourite_count"]).clip(lower=0))
    f["log_reply_count"] = np.log1p(_pick_num(df, ["reply_count"]).clip(lower=0))
    f["log_quote_count"] = np.log1p(_pick_num(df, ["quote_count"]).clip(lower=0))

    # ---- URL domains --------------------------------------------------------
    url_blob = _combine_columns_as_blob(df, [
        "entities.urls", "extended_tweet.entities.urls", "quoted_status.entities.urls",
        "retweeted_status.entities.urls", "urls",
    ], extra=full_text)
    domains = url_blob.map(_extract_domains_value)
    f["n_shortener"] = domains.map(lambda ds: sum(1 for d in ds if d in _SHORTENERS)).astype(float)
    f["has_shortener"] = (f["n_shortener"] > 0).astype(int)
    f["n_distinct_domains"] = domains.map(lambda ds: len(set(ds))).astype(float)

    # ---- description role keywords ----------------------------------------
    f["desc_official"] = desc.map(lambda s: int(bool(_KW_OFFICIAL.search(s or ""))))
    f["desc_political"] = desc.map(lambda s: int(bool(_KW_POLITICAL.search(s or ""))))
    f["desc_media"] = desc.map(lambda s: int(bool(_KW_MEDIA.search(s or ""))))
    f["desc_individual"] = desc.map(lambda s: int(bool(_KW_INDIVIDUAL.search(s or ""))))

    # ---- text shape ---------------------------------------------------------
    f["text_len"] = full_text.str.len()
    f["text_words"] = full_text.str.split().str.len().fillna(0)
    f["n_exclaim"] = full_text.str.count("!")
    f["n_question"] = full_text.str.count(r"\?")
    f["n_emoji"] = full_text.map(_count_emoji)
    letters_count = full_text.str.count(r"[A-Za-zÀ-ÿ]")
    upper_count = full_text.str.count(r"[A-ZÀ-Ý]")
    f["upper_ratio"] = upper_count / letters_count.replace(0, np.nan)

    # ---- temporal -----------------------------------------------------------
    f["tweet_hour"] = tweet_created.dt.hour.fillna(-1).astype(float)
    f["tweet_dow"] = tweet_created.dt.dayofweek.fillna(-1).astype(float)

    # ---- source / client ----------------------------------------------------
    source_name = _pick_text(df, ["source", "source_name", "client", "tweet_source"]).map(_source_name)
    f["src_is_automation"] = source_name.isin(_AUTOMATION_STRICT).astype(int)
    f["src_is_mobile"] = source_name.isin(_MOBILE).astype(int)
    f["src_is_web"] = (source_name == "Twitter Web App").astype(int)

    # ---- implicit network: quoted user -------------------------------------
    q_followers = _pick_num(df, ["quoted_status.user.followers_count", "quoted_user_followers_count", "q_followers_count"])
    q_friends = _pick_num(df, ["quoted_status.user.friends_count", "quoted_user_friends_count", "q_friends_count"])
    q_listed = _pick_num(df, ["quoted_status.user.listed_count", "quoted_user_listed_count", "q_listed_count"])
    q_verified = _pick_bool(df, ["quoted_status.user.verified", "quoted_user_verified", "q_verified"])
    f["has_quoted"] = ((q_followers > 0) | (q_friends > 0) | (q_listed > 0) | (q_verified > 0) | _nonempty(quote_blob)).astype(int)
    f["q_log_followers"] = np.log1p(q_followers.clip(lower=0))
    f["q_log_friends"] = np.log1p(q_friends.clip(lower=0))
    f["q_followers_friends_ratio"] = q_followers / q_friends.replace(0, np.nan)
    f["q_verified"] = q_verified
    f["q_log_listed"] = np.log1p(q_listed.clip(lower=0))

    # ---- build final DataFrame ---------------------------------------------
    out = pd.DataFrame(f, index=df.index).replace([np.inf, -np.inf], np.nan)
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)

    out["source_name"] = source_name.fillna("unknown").astype(str)
    out["full_text"] = full_text.fillna("").astype(str)
    out["profile_description"] = desc.fillna("").astype(str)
    out["text_plus_desc"] = (out["full_text"] + " ▁ " + out["profile_description"]).str.strip()
    out["user_key"] = _user_fingerprint_from_flat(df)

    challenge_id = _pick_text(df, ["challenge_id", "ID", "id", "tweet_id", "id_str"])
    if challenge_id.str.len().eq(0).any():
        # Last resort: row index. This should not happen for Kaggle submissions.
        challenge_id = challenge_id.mask(challenge_id.str.len().eq(0), pd.Series(np.arange(len(df)), index=df.index).astype(str))
    out["challenge_id"] = challenge_id.values

    out = _attach_labels(out, df, path=path, label_path=label_path)
    return out


# Columns that are NOT model features (ids, text, target)
META_COLS = ["user_key", "challenge_id", "label", "full_text", "profile_description", "text_plus_desc"]
CATEGORICAL_COLS = ["source_name"]


def load_features(path: str, limit: int | None = None, verbose: bool = True, label_path: str | None = None) -> pd.DataFrame:
    """Load a CSV file into Laurent-style feature DataFrame.

    CSV mode is the intended/default mode. JSONL is deliberately not used by the
    scripts, but a clear error is raised if a non-CSV path is passed.
    """
    path = str(path)
    if not path.lower().endswith(".csv"):
        raise ValueError(
            f"This CSV build expects a .csv file, got: {path}. "
            "Use data/X_train.csv and data/X_kaggle.csv, not JSONL."
        )

    raw = pd.read_csv(path, low_memory=False)
    if limit is not None:
        raw = raw.iloc[:limit].copy()
    df = extract_csv_features(raw, label_path=label_path, path=path)
    if verbose:
        label_msg = " with labels" if "label" in df.columns else " without labels"
        print(
            f"  -> {len(df)} rows from CSV{label_msg}, {df.shape[1]} feature/meta columns, "
            f"{df['user_key'].nunique()} reconstructed users"
        )
        fp_unique_rate = df["user_key"].nunique() / max(len(df), 1)
        if fp_unique_rate > 0.95:
            print("  [warn] user_key is almost unique per row; check that user.created_at/profile color columns exist in the CSV.")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Numeric feature columns (everything except meta/text and categoricals)."""
    return [c for c in df.columns if c not in META_COLS and c not in CATEGORICAL_COLS]


# Per-tweet features that are summarised at the user level.
USER_AGG_SRC = [
    "log_listed", "log_statuses", "log_favourites", "listed_per_1k_statuses",
    "is_reply", "is_quote", "n_mentions", "n_hashtags", "n_urls",
    "src_is_automation", "account_age_days", "statuses_per_day",
    "has_url", "default_profile", "text_len", "tweet_hour",
    "has_shortener", "n_distinct_domains",
]


def add_user_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """User-level summary columns broadcast per tweet."""
    gb = df.groupby("user_key")
    cols = {}
    for c in USER_AGG_SRC:
        if c in df.columns:
            cols[c + "_umean"] = gb[c].transform("mean")
            cols[c + "_ustd"] = gb[c].transform("std").fillna(0.0)
    for c in ["log_listed", "listed_per_1k_statuses", "log_statuses", "has_url", "has_shortener"]:
        if c in df.columns:
            cols[c + "_umax"] = gb[c].transform("max")
            cols[c + "_umin"] = gb[c].transform("min")
    cols["u_ntweets"] = gb["challenge_id"].transform("count").astype(float)
    cols["u_nsrc"] = gb["source_name"].transform("nunique").astype(float)
    cols["u_frac_reply"] = gb["is_reply"].transform("mean")
    cols["u_frac_auto"] = gb["src_is_automation"].transform("mean")
    cols["u_frac_url"] = gb["has_url"].transform("mean")
    cols["u_frac_quote"] = gb["is_quote"].transform("mean")
    cols["u_any_auto"] = gb["src_is_automation"].transform("max")
    cols["u_any_shortener"] = gb["has_shortener"].transform("max")
    return pd.DataFrame(cols, index=df.index).replace([np.inf, -np.inf], np.nan).fillna(0.0)
