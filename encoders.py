"""The three fixed spike encoders of E23, on one shared grid.

Every encoder maps scaled EMG [trials, 240, 8] to spikes [trials, 240, 16], values 0 or 1.
Lines 0-7 carry the positive (or upward) side of each electrode, lines 8-15 the negative side.
All are causal: a spike at step t uses samples up to and including t.

Each encoder has one cost knob, set by calibrate() so that training trials average a given
number of spikes. Calibration never sees gesture labels.

The learned encoder is in learned_encoder.py because it needs PyTorch.
"""
import itertools

import numpy as np

T, N_ELEC, N_LINES = 240, 8, 16      # 240 samples: the shortest trial has 241
BUDGETS = (30, 60, 120, 240, 480)    # mean input spikes per trial (1.2 s at 200 Hz)
TOL = 0.10                           # fixed encoders must land within 10%
LOG_C = 20.0                         # curvature of the logarithmic latency map

OPTIONS = {
    "rate": [dict(spacing=s, map=m) for s, m in itertools.product(("random", "even"), ("linear", "sqrt"))],
    "latency": [dict(frame=f, map=m) for f, m in itertools.product((4, 8), ("linear", "log"))],
    "delta": [dict(threshold=h, refractory=r) for h, r in itertools.product(("shared", "electrode"), (0, 1))],
}


def scale_emg(X, person, train):
    """Centre and scale each electrode per person, using that person's training trials only."""
    Z = np.empty_like(X, dtype=np.float32)
    for p in np.unique(person):
        ref = X[(person == p) & train].reshape(-1, X.shape[2])
        Z[person == p] = (X[person == p] - ref.mean(0)) / (ref.std(0) + 1e-6)
    return Z


def split_sign(Z):
    """[.., 8] signed -> [.., 16] non-negative: positive part, then negative part."""
    return np.concatenate([np.maximum(Z, 0), np.maximum(-Z, 0)], axis=2)


def fit_constants(Z_train):
    """Label-free constants shared by all settings, from training trials."""
    c = {"diff": np.abs(np.diff(Z_train, axis=1)).mean((0, 1)) + 1e-6}
    c["diff"] = c["diff"] / c["diff"].mean()
    for f in (4, 8):
        c[f"ref{f}"] = float(np.quantile(frame_values(Z_train, f), 0.99))
    return c


def frame_values(Z, f):
    A = split_sign(Z)
    n, t, k = A.shape
    return A.reshape(n, t // f, f, k).mean(axis=2)


def encode_rate(Z, gain, opt, const, seed=0):
    A = split_sign(Z)
    if opt["map"] == "sqrt":
        A = np.sqrt(A)
    P = np.clip(gain * A, 0, 1)
    if opt["spacing"] == "random":
        # the random numbers do not depend on the signal
        U = np.random.default_rng(seed).random(P.shape, dtype=np.float32)
        return (U < P).astype(np.uint8)
    S = np.zeros(P.shape, np.uint8)
    acc = np.full((P.shape[0], P.shape[2]), 0.5, np.float32)  # start half full: no late first spike
    for t in range(P.shape[1]):
        acc += P[:, t]
        fire = acc >= 1
        S[:, t] = fire
        acc -= fire
    return S


def encode_latency(Z, tau, opt, const, seed=0):
    """One spike per frame and line. Frame j is summed up, then sent during frame j + 1."""
    f = opt["frame"]
    V = frame_values(Z, f)
    u = np.clip(V / const[f"ref{f}"], 0, 1)
    if opt["map"] == "log":
        u = np.log1p(LOG_C * u) / np.log1p(LOG_C)
    slot = np.minimum(((1 - u) * f).astype(int), f - 1)       # large value -> early slot
    S = np.zeros((Z.shape[0], Z.shape[1], N_LINES), np.uint8)
    n, j, k = np.nonzero(V[:, :-1] >= tau)                    # the last frame has no time left
    S[n, (j + 1) * f + slot[n, j, k], k] = 1
    return S


def encode_delta(Z, theta, opt, const, seed=0):
    """Up or down spike when the signal has moved by theta; at most one per step and electrode."""
    th = theta * (const["diff"] if opt["threshold"] == "electrode" else np.ones(N_ELEC))
    th = th.astype(np.float32)
    S = np.zeros((Z.shape[0], Z.shape[1], N_LINES), np.uint8)
    ref = Z[:, 0].copy()
    quiet = np.zeros(ref.shape, int)
    for t in range(1, Z.shape[1]):
        d = Z[:, t] - ref
        free = quiet == 0
        up, dn = free & (d >= th), free & (d <= -th)
        S[:, t, :N_ELEC], S[:, t, N_ELEC:] = up, dn
        ref += th * up - th * dn                              # what is left over is carried on
        quiet = np.where(up | dn, opt["refractory"], np.maximum(quiet - 1, 0))
    return S


ENCODE = {"rate": encode_rate, "latency": encode_latency, "delta": encode_delta}


def calibrate(name, opt, budget, Z_train, const, seed=0):
    """Find the knob that gives `budget` spikes per training trial. Returns knob, achieved mean."""
    if name == "latency":     # exact: the threshold is a quantile of the frame values
        v = np.sort(frame_values(Z_train, opt["frame"])[:, :-1].ravel())[::-1]
        want = int(budget * len(Z_train))
        knob = float(v[want - 1]) if want <= len(v) else 0.0
        return knob, float(encode_latency(Z_train, knob, opt, const).sum() / len(Z_train))
    rising = name == "rate"   # more gain, more spikes; more threshold, fewer spikes
    lo, hi = np.log(1e-4), np.log(1e3)
    best = None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        m = float(ENCODE[name](Z_train, np.exp(mid), opt, const, seed).sum() / len(Z_train))
        if best is None or abs(m - budget) < abs(best[1] - budget):
            best = (float(np.exp(mid)), m)
        if abs(m - budget) <= 0.005 * budget:
            break
        if (m < budget) == rising:
            lo = mid
        else:
            hi = mid
    return best
