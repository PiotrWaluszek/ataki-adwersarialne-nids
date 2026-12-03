# Cleaning, splitting and scaling. Each cleaning step does one thing and returns
# a new table, so the notebook can show how many records each step removes.
import json

import numpy as np
from sklearn.model_selection import train_test_split

from .data import LABEL, feature_columns


# ---------------------------------------------------------------- cleaning

def drop_nan_inf(df):
    cols = feature_columns(df)
    ok = np.isfinite(df[cols].to_numpy(dtype="float64")).all(axis=1)
    return df[ok]


# Exact repeats (same features and same label); keeps the first one.
def drop_duplicates(df, cols=None):
    cols = cols or feature_columns(df)
    return df.drop_duplicates(subset=cols + [LABEL])


# Records with identical features but different labels. Call after drop_duplicates:
# any record that still has a twin must then have a different label.
# Returns (table, number_of_groups).
def drop_conflicting_labels(df, cols=None):
    cols = cols or feature_columns(df)
    conflict = df.duplicated(subset=cols, keep=False)
    groups = int(df.loc[conflict, cols].drop_duplicates().shape[0])
    return df[~conflict], groups


# Negative values are measurement errors, except -1 in the TCP window columns,
# which means "no window" (e.g. UDP traffic) and is kept.
def drop_negative(df, window_cols):
    other = [c for c in feature_columns(df) if c not in window_cols]
    bad = (df[other] < 0).any(axis=1) | (df[window_cols] < -1).any(axis=1)
    return df[~bad]


# Model inputs: everything except the port, constant and duplicated columns.
def input_features(df, cfg):
    k = cfg["columns"]
    dropped = {k["port"], *k["constant"], *k["duplicated"].keys()}
    return [c for c in feature_columns(df) if c not in dropped]


def find_constant(df):
    return [c for c in feature_columns(df) if df[c].nunique() == 1]


# Pairs of columns that hold identical values in every record.
def find_identical_pairs(df, skip=()):
    cols = [c for c in feature_columns(df) if c not in skip]
    arr = {c: df[c].to_numpy() for c in cols}
    return [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:]
            if np.array_equal(arr[a], arr[b])]


# The CSV has no protocol column, so a flow counts as TCP if it has any TCP flag
# or a TCP window.
def has_tcp(df, cfg):
    k = cfg["columns"]
    return (df[k["tcp_flags"]].sum(axis=1) > 0) | (df[k["tcp_window"]] != -1).any(axis=1)


# ------------------------------------------------------------------- split

# Stratified train / val / test split by the 3-class label.
def split(df, cfg):
    s = cfg["split"]
    rest = s["val"] + s["test"]
    train, tmp = train_test_split(df, test_size=rest, stratify=df[LABEL], random_state=s["seed"])
    val, test = train_test_split(tmp, test_size=s["test"] / rest, stratify=tmp[LABEL],
                                 random_state=s["seed"])
    return train, val, test


# ----------------------------------------------------------------- scaling

# log1p followed by Min-Max to [0, 1]. TCP window columns are shifted by 1 first
# (-1 means "no window"). fit() must only ever see training data.
class LogMinMax:
    def __init__(self, features, window_cols):
        self.features = list(features)
        self.shift = np.array([1.0 if c in window_cols else 0.0 for c in self.features])
        self.min_ = None
        self.max_ = None

    def _log(self, X):
        X = np.asarray(X, dtype="float64") + self.shift
        if (X < 0).any():
            raise ValueError("negative value before log - data is not cleaned")
        return np.log1p(X)

    def _range(self):
        return np.where(self.max_ > self.min_, self.max_ - self.min_, 1.0)

    def fit(self, df):
        L = self._log(df[self.features].to_numpy())
        self.min_, self.max_ = L.min(axis=0), L.max(axis=0)
        return self

    def transform(self, df, clip=True):
        return self.transform_array(df[self.features].to_numpy(), clip)

    # Same as transform, for a plain array with columns in self.features order.
    def transform_array(self, A, clip=True):
        S = (self._log(A) - self.min_) / self._range()
        if clip:
            S = np.clip(S, 0.0, 1.0)
        return S.astype("float32")

    # Scaler for a subset of the features (e.g. the ones the model uses).
    def subset(self, features):
        idx = [self.features.index(f) for f in features]
        s = LogMinMax(features, [])
        s.shift, s.min_, s.max_ = self.shift[idx], self.min_[idx], self.max_[idx]
        return s

    # From the [0, 1] scale back to physical units (microseconds, bytes, packets).
    def inverse(self, S):
        L = np.asarray(S, dtype="float64") * self._range() + self.min_
        return np.expm1(L) - self.shift

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"features": self.features, "shift": self.shift.tolist(),
                       "min": self.min_.tolist(), "max": self.max_.tolist()}, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        s = cls(d["features"], [])
        s.shift, s.min_, s.max_ = np.array(d["shift"]), np.array(d["min"]), np.array(d["max"])
        return s
