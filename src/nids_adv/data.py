# Loading raw CIC-IDS2017 CSV files.
import pandas as pd

from .config import ROOT, load_config

LABEL = "Label"


# Days are stored with different float precision (Monday 15 digits, Tue/Wed 10),
# e.g. 666666.666666667 vs 666666.6667. Round to a common precision so that
# identical flows from different days compare as equal.
def unify_precision(df, digits):
    fmt = "{:.%dg}" % digits
    for c in df.columns:
        if str(df[c].dtype).startswith("float"):
            df[c] = df[c].map(lambda v: float(fmt.format(v)))
    return df


# Read one day. Column names in the files have leading spaces, so strip them.
# 'Fwd Header Length' appears twice; pandas names the copy 'Fwd Header Length.1'.
def load_day(filename, cfg=None, unify=True):
    cfg = cfg or load_config()
    df = pd.read_csv(ROOT / cfg["data"]["raw_dir"] / filename, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df[LABEL] = df[LABEL].astype(str).str.strip()
    if unify:
        df = unify_precision(df, cfg["data"]["significant_digits"])
    return df


# All numeric columns (everything except the label).
def feature_columns(df):
    return [c for c in df.columns if c != LABEL]


# Records per class, in a fixed order.
def count_classes(df, classes):
    vc = df[LABEL].value_counts()
    return {k: int(vc.get(k, 0)) for k in classes}
