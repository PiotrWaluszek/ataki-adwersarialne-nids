import numpy as np
import pandas as pd

from nids_adv.data import unify_precision
from nids_adv.preprocess import (LogMinMax, drop_conflicting_labels, drop_duplicates,
                                 drop_nan_inf, drop_negative)

WIN = "Init_Win_bytes_forward"


def _df():
    return pd.DataFrame({
        "a": [1.0, 1.0, 2.0, np.inf, 5.0, 5.0, -3.0, 7.0],
        WIN: [-1, -1, 10, 3, 4, 4, 5, -1],
        "Label": ["BENIGN"] * 5 + ["DoS Hulk"] + ["BENIGN"] * 2,
    })


def test_cleaning_steps():
    d = drop_nan_inf(_df());           assert len(d) == 7      # Inf row gone
    d = drop_duplicates(d);            assert len(d) == 6      # repeated (1, -1, BENIGN) gone
    d, groups = drop_conflicting_labels(d)
    assert groups == 1 and len(d) == 4                         # both (5, 4) rows gone
    d = drop_negative(d, [WIN])
    assert len(d) == 3 and (d["a"] >= 0).all()                 # -3 gone, -1 window kept
    assert (d[WIN] == -1).sum() == 2


def test_scaler_round_trip():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.integers(0, 10**8, 500).astype(float),
                       WIN: rng.integers(-1, 65535, 500).astype(float)})
    s = LogMinMax(["x", WIN], [WIN]).fit(df)
    S = s.transform(df)
    assert S.min() >= 0 and S.max() <= 1
    back = s.inverse(s.transform(df, clip=False).astype("float64"))
    assert np.allclose(back, df.to_numpy(), rtol=1e-4, atol=1.0)


def test_scaler_clips_values_outside_training_range():
    s = LogMinMax(["x"], []).fit(pd.DataFrame({"x": [0.0, 10.0, 100.0]}))
    assert s.transform(pd.DataFrame({"x": [1e9]}))[0, 0] == 1.0


def test_unify_precision():
    d = unify_precision(pd.DataFrame({"a": [666666.666666667, 0.123456789012345], "b": [1, 2]}), 10)
    assert d["a"].tolist() == [666666.6667, 0.123456789] and d["b"].tolist() == [1, 2]

