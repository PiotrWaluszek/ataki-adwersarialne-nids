import keras
import numpy as np
import pandas as pd

from nids_adv.attacks import fgsm, pgd, pgd_restarts, random_noise, rule_violations


def _model(n=6):
    keras.utils.set_random_seed(0)
    return keras.Sequential([keras.Input((n,)), keras.layers.Dense(8, activation="relu"), keras.layers.Dense(1)])


def _data(n=6):
    return np.random.default_rng(0).uniform(0, 1, (200, n)).astype("float32")


def test_unconstrained_attacks_stay_in_eps_ball_and_unit_box():
    model, X = _model(), _data()
    for attack in (fgsm, pgd):
        X_adv = attack(model, X, 0.1)
        assert np.abs(X_adv - X).max() <= 0.1 + 1e-6
        assert X_adv.min() >= 0 and X_adv.max() <= 1


def test_mask_only_increases_allowed_features():
    model, X = _model(), _data()
    mask = np.array([1, 0, 1, 0, 0, 1])
    for attack in (fgsm, pgd, lambda m, x, e, k: random_noise(x, e, k)):
        delta = attack(model, X, 0.2, mask) - X
        assert (delta >= -1e-7).all() and delta.max() <= 0.2 + 1e-6
        assert np.abs(delta[:, mask == 0]).max() == 0


def test_attack_lowers_the_logit():
    model, X = _model(), _data()
    before = model(X).numpy().mean()
    assert model(pgd(model, X, 0.1)).numpy().mean() < before
    assert model(fgsm(model, X, 0.1)).numpy().mean() < before


def test_rules():
    d = pd.DataFrame({"Fwd Packet Length Min": [0, 50], "Fwd Packet Length Max": [100, 40],
                      "Total Length of Fwd Packets": [150, 40], "Total Fwd Packets": [2, 1.5]})
    v = rule_violations(d, list(d.columns))
    assert not v.iloc[0].any()                                  # consistent flow
    assert v.loc[1, "Fwd Packet Length: Min ≤ Max"] and v.loc[1, "całkowita liczba pakietów"]
    assert "Active: Min ≤ Mean ≤ Max" not in v                  # features not available


def test_consistent_repair_fixes_rules_and_stays_in_box():
    from nids_adv.attacks import ConsistentRepair
    from nids_adv.preprocess import LogMinMax
    rng = np.random.default_rng(0)
    n = rng.integers(1, 20, 300).astype(float)
    smin = rng.uniform(0, 50, 300)
    smax = smin + rng.uniform(0, 500, 300)
    flows = pd.DataFrame({
        "Total Fwd Packets": n, "Fwd Packet Length Min": smin, "Fwd Packet Length Max": smax,
        "Total Length of Fwd Packets": n * (smin + smax) / 2 + smax * (n == 1) * 0,
        "Fwd Packet Length Std": (smax - smin) / 3, "Fwd Header Length": 32 * n,
        "Fwd IAT Mean": rng.uniform(0, 1e5, 300), "Active Min": rng.uniform(0, 1e3, 300)})
    flows["Total Length of Fwd Packets"] = np.maximum(flows["Total Length of Fwd Packets"], smax)
    flows["Fwd IAT Max"] = flows["Fwd IAT Mean"] * 2
    flows["Fwd IAT Total"] = flows["Fwd IAT Max"] * 3
    flows["Active Mean"] = flows["Active Min"] * 1.5
    flows["Active Max"] = flows["Active Mean"] * 2
    features = list(flows.columns)
    assert not rule_violations(flows, features).any().any()

    scaler = LogMinMax(features, []).fit(flows)
    X = scaler.transform(flows)
    low, high = np.zeros(len(features), "float32"), np.full(len(features), 0.2, "float32")
    X_adv = np.clip(X + rng.uniform(0, 0.2, X.shape), 0, 1).astype("float32")
    repaired = ConsistentRepair(scaler, features)(X_adv, X, low, high)
    assert (repaired >= X - 1e-6).all() and (repaired <= np.clip(X + 0.2, 0, 1) + 1e-6).all()
    assert not rule_violations(pd.DataFrame(scaler.inverse(repaired), columns=features), features).any().any()


def test_pgd_with_restarts_stays_in_box_and_is_not_weaker():
    model, X = _model(), _data()
    mask = np.array([1, 0, 1, 0, 0, 1])
    strong = pgd_restarts(model, X, 0.1, mask, steps=10, restarts=2)
    delta = strong - X
    assert (delta >= -1e-7).all() and delta.max() <= 0.1 + 1e-6 and np.abs(delta[:, mask == 0]).max() == 0
    assert (model(strong).numpy() <= model(pgd(model, X, 0.1, mask, steps=10)).numpy() + 1e-5).all()
