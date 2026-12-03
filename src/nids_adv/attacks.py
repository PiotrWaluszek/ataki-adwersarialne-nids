# Gradient attacks on the MLP (white-box, evasion). They work in the scaled [0, 1]
# space and push the logit down, i.e. make an attack flow look like normal traffic.
# The gradient is taken on the logit, before the sigmoid, so it does not vanish
# for very confident predictions.
import numpy as np
import pandas as pd
import tensorflow as tf


def logit_gradient(model, X, batch_size=8192, return_logit=False):
    grads, logits = [], []
    for i in range(0, len(X), batch_size):
        x = tf.convert_to_tensor(X[i:i + batch_size], dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(x)
            logit = model(x, training=False)[:, 0]
        grads.append(tape.gradient(logit, x).numpy())
        logits.append(logit.numpy())
    if return_logit:
        return np.concatenate(grads), np.concatenate(logits)
    return np.concatenate(grads)


# Allowed change of each feature. Without the mask: anything in [-eps, eps].
# With the mask (0/1 per feature): only mask features, and only upwards, [0, eps].
def _bounds(n_features, eps, mask):
    if mask is None:
        return np.full(n_features, -eps, "float32"), np.full(n_features, eps, "float32")
    return np.zeros(n_features, "float32"), (eps * np.asarray(mask)).astype("float32")


def _project(X_adv, X, low, high, repair=None):
    X_adv = np.clip(X + np.clip(X_adv - X, low, high), 0.0, 1.0)
    return X_adv if repair is None else repair(X_adv, X, low, high)


# FGSM: one step of size eps against the sign of the gradient.
# `repair` (optional) pulls each sample back to a consistent flow, see ConsistentRepair.
def fgsm(model, X, eps, mask=None, repair=None):
    low, high = _bounds(X.shape[1], eps, mask)
    return _project(X - eps * np.sign(logit_gradient(model, X)), X, low, high, repair)


# PGD: many small steps, after each one back into the allowed range. Returns, for each
# sample, the step with the lowest logit (so a later, worse step cannot undo progress).
# With `repair`, the steps accumulate on a continuous copy and only the evaluated sample
# is repaired (gradient taken at the repaired sample): rounding the packet count after
# every small step would otherwise cancel each step and PGD could never add a packet.
def pgd(model, X, eps, mask=None, steps=20, repair=None, start=None):
    low, high = _bounds(X.shape[1], eps, mask)
    step_size = 2.5 * eps / steps
    X_cont = X.copy() if start is None else start.copy()
    best, best_logit = X.copy(), np.full(len(X), np.inf)
    for step in range(steps + 1):
        X_eval = X_cont if repair is None else repair(X_cont, X, low, high)
        grad, logit = logit_gradient(model, X_eval, return_logit=True)
        better = logit < best_logit
        best[better], best_logit[better] = X_eval[better], logit[better]
        if step < steps:
            X_cont = _project(X_cont - step_size * np.sign(grad), X, low, high)
    return best


# Stronger PGD for checking a defence: several runs, the first from the clean point
# and the others from random points inside the allowed box; for each sample the run
# that pushes the logit lowest wins. If this finds much more than plain PGD, the
# robustness seen with plain PGD is (partly) apparent.
def pgd_restarts(model, X, eps, mask=None, steps=100, restarts=5, repair=None, seed=0):
    rng = np.random.default_rng(seed)
    low, high = _bounds(X.shape[1], eps, mask)
    best = pgd(model, X, eps, mask, steps, repair)
    best_logit = model.predict(best, batch_size=8192, verbose=0)[:, 0]
    for _ in range(restarts):
        start = _project(X + rng.uniform(low, high, X.shape).astype("float32"), X, low, high)
        candidate = pgd(model, X, eps, mask, steps, repair, start=start)
        logit = model.predict(candidate, batch_size=8192, verbose=0)[:, 0]
        better = logit < best_logit
        best[better], best_logit[better] = candidate[better], logit[better]
    return best


# Random change of the same size, as a baseline: is the model fooled by the
# direction the attack chooses, or by any change at all? Each allowed feature moves
# by -eps or +eps (with the mask: by 0 or +eps).
def random_noise(X, eps, mask=None, seed=0, repair=None):
    rng = np.random.default_rng(seed)
    low, high = _bounds(X.shape[1], eps, mask)
    if mask is None:
        delta = eps * rng.choice([-1.0, 1.0], X.shape)
    else:
        delta = eps * rng.integers(0, 2, X.shape) * np.asarray(mask)
    return _project((X + delta).astype("float32"), X, low, high, repair).astype("float32")


# Relations that hold in a real flow, written on physical values (bytes, packets,
# microseconds). Each rule lists the features it needs; a rule is checked only if
# the model sees all of them (features the model does not see are not changed by
# the attacker and a real flow could have any value there).

# a <= b with a small margin for float32 rounding of the scaled values
def _le(a, b, tol=1e-3):
    return a <= b * (1 + tol) + tol


RULES = {
    "Fwd Packet Length: Min ≤ Max": (
        ["Fwd Packet Length Min", "Fwd Packet Length Max"],
        lambda d: _le(d["Fwd Packet Length Min"], d["Fwd Packet Length Max"])),
    "największy pakiet ≤ suma bajtów": (
        ["Fwd Packet Length Max", "Total Length of Fwd Packets"],
        lambda d: _le(d["Fwd Packet Length Max"], d["Total Length of Fwd Packets"])),
    "suma bajtów ≤ pakiety × największy": (
        ["Total Length of Fwd Packets", "Total Fwd Packets", "Fwd Packet Length Max"],
        lambda d: _le(d["Total Length of Fwd Packets"], d["Total Fwd Packets"] * d["Fwd Packet Length Max"])),
    "suma bajtów ≥ pakiety × najmniejszy": (
        ["Total Length of Fwd Packets", "Total Fwd Packets", "Fwd Packet Length Min"],
        lambda d: _le(d["Total Fwd Packets"] * d["Fwd Packet Length Min"], d["Total Length of Fwd Packets"])),
    "odchylenie ≤ największy − najmniejszy": (
        ["Fwd Packet Length Std", "Fwd Packet Length Max", "Fwd Packet Length Min"],
        lambda d: _le(d["Fwd Packet Length Std"], d["Fwd Packet Length Max"] - d["Fwd Packet Length Min"])),
    "Fwd IAT: Mean ≤ Max ≤ Total": (
        ["Fwd IAT Mean", "Fwd IAT Max", "Fwd IAT Total"],
        lambda d: _le(d["Fwd IAT Mean"], d["Fwd IAT Max"]) & _le(d["Fwd IAT Max"], d["Fwd IAT Total"])),
    "Active: Min ≤ Mean ≤ Max": (
        ["Active Min", "Active Mean", "Active Max"],
        lambda d: _le(d["Active Min"], d["Active Mean"]) & _le(d["Active Mean"], d["Active Max"])),
    "całkowita liczba pakietów": (
        ["Total Fwd Packets"],
        lambda d: (d["Total Fwd Packets"] - d["Total Fwd Packets"].round()).abs() < 0.01),
    "nagłówki ≥ 20 B na pakiet": (
        ["Fwd Header Length", "Total Fwd Packets"],
        lambda d: _le(20 * d["Total Fwd Packets"], d["Fwd Header Length"])),
}


# Which rules does each flow break? `physical` is a DataFrame of physical values;
# only rules whose features are all in `features` are checked.
def rule_violations(physical, features):
    return pd.DataFrame({name: ~rule(physical) for name, (needed, rule) in RULES.items()
                         if set(needed) <= set(features)}, index=physical.index)


# ---------------------------------------------------------------- consistent attack

PACKETS, BYTES, HEADER = "Total Fwd Packets", "Total Length of Fwd Packets", "Fwd Header Length"
SIZE_MAX, SIZE_MIN, SIZE_STD = "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Std"
IAT_TOTAL, IAT_MEAN, IAT_MAX = "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Max"
ACTIVE_MIN, ACTIVE_MEAN, ACTIVE_MAX = "Active Min", "Active Mean", "Active Max"


# Pulls perturbed flows back to flows that obey RULES. Works on physical values and
# never leaves the allowed box [original + low, original + high] (scaled space): when
# two features disagree, it gives back part of the attacker's change instead of
# pushing another feature past eps, so eps means the same as in the other variants.
# - packets are whole: the count is rounded down,
# - every added packet carries headers: Fwd Header Length grows by the original
#   average header size per packet (the attacker cannot add packets without headers),
# - min <= mean <= max <= total and the byte-count relations hold.
# `scaler` is the LogMinMax for exactly `features` (LogMinMax.subset).
class ConsistentRepair:
    def __init__(self, scaler, features, rounds=3):
        self.scaler, self.rounds = scaler, rounds
        self.col = {f: i for i, f in enumerate(features)}

    def __call__(self, X_adv, X, low, high):
        box_low, box_high = np.clip(X + low, 0, 1), np.clip(X + high, 0, 1)
        P = self.scaler.inverse(X_adv)
        self.P0, self.lo, self.hi = self.scaler.inverse(X), self.scaler.inverse(box_low), self.scaler.inverse(box_high)
        self.P = P
        for _ in range(self.rounds):
            self._packets()
            self._sizes()
            self._bytes()
            self._order(IAT_MEAN, IAT_MAX, IAT_TOTAL)
            self._order(ACTIVE_MIN, ACTIVE_MEAN, ACTIVE_MAX)
        self._packets()
        return np.clip(self.scaler.transform_array(P, clip=False), box_low, box_high).astype("float32")

    def _has(self, *names):
        return all(n in self.col for n in names)

    def _get(self, name):
        return self.P[:, self.col[name]]

    def _set(self, name, value):          # always stays inside the box
        j = self.col[name]
        self.P[:, j] = np.clip(value, self.lo[:, j], self.hi[:, j])

    # whole packets; the header length follows the packet count
    def _packets(self):
        if not self._has(PACKETS):
            return
        n0 = np.round(self.P0[:, self.col[PACKETS]])
        n = np.maximum(np.floor(self._get(PACKETS) + 1e-3), n0)
        if self._has(HEADER):
            h0 = self.P0[:, self.col[HEADER]]
            per_packet = h0 / np.maximum(n0, 1)
            room = np.floor((self.hi[:, self.col[HEADER]] - h0) / np.maximum(per_packet, 1e-9) + 1e-6)
            n = np.minimum(n, n0 + np.maximum(room, 0))       # not more packets than the header box allows
            self._set(HEADER, h0 + (n - n0) * per_packet)
        self._set(PACKETS, n)

    # Fwd Packet Length: min <= max and std <= max - min
    def _sizes(self):
        if not self._has(SIZE_MIN, SIZE_MAX):
            return
        self._set(SIZE_MAX, np.maximum(self._get(SIZE_MAX), self._get(SIZE_MIN)))
        self._set(SIZE_MIN, np.minimum(self._get(SIZE_MIN), self._get(SIZE_MAX)))
        if self._has(SIZE_STD):
            std = self._get(SIZE_STD)
            self._set(SIZE_MAX, np.maximum(self._get(SIZE_MAX), self._get(SIZE_MIN) + std))
            self._set(SIZE_MIN, np.minimum(self._get(SIZE_MIN), self._get(SIZE_MAX) - std))
            self._set(SIZE_STD, np.minimum(std, self._get(SIZE_MAX) - self._get(SIZE_MIN)))

    # bytes: max <= total, packets * min <= total <= packets * max
    def _bytes(self):
        if not self._has(PACKETS, BYTES, SIZE_MAX, SIZE_MIN):
            return
        n = self._get(PACKETS)
        self._set(BYTES, np.maximum.reduce([self._get(BYTES), self._get(SIZE_MAX), n * self._get(SIZE_MIN)]))
        b = self._get(BYTES)
        self._set(SIZE_MAX, np.minimum(self._get(SIZE_MAX), b))
        self._set(SIZE_MIN, np.minimum(self._get(SIZE_MIN), b / np.maximum(n, 1)))
        self._set(SIZE_MAX, np.maximum(self._get(SIZE_MAX), b / np.maximum(n, 1)))
        self._set(BYTES, np.minimum(self._get(BYTES), n * self._get(SIZE_MAX)))
        # still too many packets for the bytes: give back some of the added packets
        b, size_min = self._get(BYTES), self._get(SIZE_MIN)
        fits = np.floor(b / np.maximum(size_min, 1e-9) + 1e-6)
        self._set(PACKETS, np.where(n * size_min > b * (1 + 1e-6), np.maximum(fits, np.round(self.P0[:, self.col[PACKETS]])), n))

    # small <= middle <= large (e.g. IAT mean <= max <= total, Active min <= mean <= max)
    def _order(self, small, middle, large):
        if not self._has(small, middle, large):
            return
        self._set(middle, np.maximum(self._get(middle), self._get(small)))
        self._set(large, np.maximum(self._get(large), self._get(middle)))
        self._set(middle, np.minimum(self._get(middle), self._get(large)))
        self._set(small, np.minimum(self._get(small), self._get(middle)))
