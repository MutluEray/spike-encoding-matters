"""Opens session 3 and applies the pre-specified rules of E23 (H1, H2, H3).

Run once, after train.py has printed DONE:  python3 analyse.py
Writes results/verdicts.json. The random seed is fixed, so a rerun gives the same numbers.
"""
import json
from pathlib import Path

import numpy as np

ENC = ("rate", "latency", "delta", "learned")
NETS = ("wide", "deep", "recurrent")
KEY, T, HOLD = 240, 240, 10        # HOLD: 10 samples, 50 ms at the nominal 200 Hz
ACC_MARGIN, TIME_MARGIN = 2.0, 10  # H2: points, samples
EARLY_LOSS = 0.02                  # early answers may lose at most 2 points on validation
CUTS = np.round(np.arange(0.30, 1.00, 0.01), 2)
B = 2000
WIDTH = 128
KERNELS = (4, 8, 16, 32)


def ready(conf, pred):
    """Lowest confidence over the last HOLD samples, or -1 where the class changed in them."""
    w = np.lib.stride_tricks.sliding_window_view(conf.astype(np.float32), HOLD, axis=1).min(2)
    p = np.lib.stride_tricks.sliding_window_view(pred, HOLD, axis=1)
    m = np.where(p.min(2) == p.max(2), w, -1.0)
    return np.concatenate([np.full((len(m), HOLD - 1), -1.0), m], axis=1)


def decide(m, pred, cut):
    """Samples seen when the decision is made, and the answer. No decision: T and the last answer."""
    hit = m >= cut
    any_, first = hit.any(1), hit.argmax(1)
    t = np.where(any_, first, T - 1)
    return np.where(any_, first + 1, T), pred[np.arange(len(pred)), t]


def load(rec, y, split):
    z = np.load(f"results/fits/{rec['name']}.npz")
    yv, yt = y[split == "val"], y[split == "test"]
    mv, mt = ready(z["val_conf"], z["val_pred"]), ready(z["test_conf"], z["test_pred"])
    full = (z["val_pred"][:, -1] == yv).mean()
    cut = 1.01                                    # above every cutoff: never decides early
    for c in CUTS[::-1]:                          # go down while the early answers stay good enough
        if (decide(mv, z["val_pred"], c)[1] == yv).mean() < full - EARLY_LOSS - 1e-9:
            break
        cut = float(c)
    t, a = decide(mt, z["test_pred"], cut)
    return dict(ok=z["test_pred"][:, -1] == yt, early=a == yt, answer=a, t=t, cut=cut,
                spikes=z["test_in"].mean(), hidden=z["test_hidden"].sum(1).mean(), val=full)


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def main():
    d = np.load("data/pinch_trials.npz")
    y, split, person = d["y"], d["split"], d["person"]
    pt = person[split == "test"]
    people = np.unique(pt)
    rows = np.array([np.flatnonzero(pt == p) for p in people])     # [people, 20 trials]
    plan = json.loads(Path("results/plan.json").read_text())
    S, budgets = plan["seeds"], plan["budgets"]
    fits = {}
    for f in Path("results/fits").glob("*.json"):
        r = json.loads(f.read_text())
        if r["seed"] < 100:
            r["name"] = f.stem
            fits.setdefault((r["enc"], r["net"], r["budget"]), {})[r["seed"]] = r
    cells = [(e, "wide", b) for e in ENC for b in budgets] + \
            [(e, n, KEY) for e in ENC for n in NETS[1:]] + [("analog", "wide", 0)]
    R = {}
    for c in cells:
        assert len(fits.get(c, {})) == S, f"missing fits for {c}: run train.py again"
        L = [load(fits[c][s], y, split) for s in range(S)]
        R[c] = {k: np.stack([l[k] for l in L])[:, rows] for k in ("ok", "early", "t")}  # [seed, person, trial]
        R[c].update({k: np.array([l[k] for l in L]) for k in ("spikes", "hidden", "val", "cut")})
        R[c]["matched"] = all(fits[c][s]["matched"] for s in range(S))
        R[c]["opt"] = fits[c][0]["opt"]

    # 5 trials per gesture and person, so the plain mean per person is the balanced accuracy
    acc = {c: 100 * R[c]["ok"].mean(2) for c in cells}              # [seed, person]
    rng = np.random.default_rng(23)
    ip = rng.integers(0, len(people), (B, len(people)))
    ia = {c: rng.integers(0, S, (B, S)) for c in cells}             # seeds drawn per cell
    boot = {c: np.stack([acc[c][ia[c][b]][:, ip[b]].mean() for b in range(B)]) for c in cells}
    tmed = {c: float(np.median(R[c]["t"])) for c in cells}
    tboot = {c: np.stack([np.median(R[c]["t"][ia[c][b]][:, ip[b]]) for b in range(B)]) for c in cells}
    out = {"plan": plan, "cells": {}}

    print("SESSION 3, 22 people. Accuracy with 95% interval; decision time in samples (x 5 = nominal ms)")
    print(f"{'encoder':9s}{'network':10s}{'budget':>6s} {'spikes':>7s} {'accuracy':>9s} {'interval':>14s} "
          f"{'seed SD':>8s} {'time':>5s} {'early acc':>9s} {'undecided':>9s} {'val':>6s}")
    for c in cells:
        r, lo_hi = R[c], ci(boot[c])
        o = dict(accuracy=float(acc[c].mean()), ci=lo_hi, seed_sd=float(acc[c].mean(1).std(ddof=1)),
                 spikes=float(r["spikes"].mean()), hidden=float(r["hidden"].mean()),
                 time_samples=tmed[c], time_ci=ci(tboot[c]), early_accuracy=float(100 * r["early"].mean()),
                 undecided=float(100 * (r["t"] == T).mean()), val=float(100 * r["val"].mean()),
                 matched=r["matched"], person_accuracy=acc[c].mean(0).tolist(), cutoffs=r["cut"].tolist())
        if c[1] == "wide" and c[0] != "analog":
            o["synaptic_ops"] = o["spikes"] * WIDTH + o["hidden"] * 4
            o["encoder_multiplications"] = KERNELS[r["opt"]] * 8 * 16 * T if c[0] == "learned" else 0
        out["cells"]["|".join(map(str, c))] = o
        print(f"{c[0]:9s}{c[1]:10s}{c[2]:6d} {o['spikes']:7.0f} {o['accuracy']:8.1f}% "
              f"{lo_hi[0]:6.1f} to {lo_hi[1]:4.1f} {o['seed_sd']:8.1f} {tmed[c]:5.0f} "
              f"{o['early_accuracy']:8.1f}% {o['undecided']:8.0f}% {o['val']:5.1f}%"
              f"{'' if r['matched'] else '  spike budget missed'}")

    # H1: encoder effect against network effect, at the key budget
    def ratio(get, encs):
        M = np.array([[get((e, n, KEY)) for n in NETS] for e in encs])   # [encoder, network, ...]
        se, sn = M.mean(1).std(0, ddof=1), M.mean(0).std(0, ddof=1)
        return se / sn, M.mean(1), M.mean(0), se, sn

    q, me, mn, se, sn = ratio(lambda c: acc[c].mean(), ENC)
    qci = ci(ratio(lambda c: boot[c], ENC)[0])
    h1 = "SUPPORTED" if q >= 2 and qci[0] > 1 else "REFUTED" if qci[1] < 1 else "UNRESOLVED"
    gap = float(me.max() - me.min())
    q3 = ratio(lambda c: acc[c].mean(), ENC[:3])[0]
    q3ci = ci(ratio(lambda c: boot[c], ENC[:3])[0])
    out["H1"] = dict(verdict=h1, Q=float(q), ci=qci, sd_encoder=float(se), sd_network=float(sn),
                     encoder_means=dict(zip(ENC, me.tolist())), network_means=dict(zip(NETS, mn.tolist())),
                     encoder_gap_points=gap, network_gap_points=float(mn.max() - mn.min()),
                     fixed_only_Q=float(q3), fixed_only_ci=q3ci)
    print(f"\nH1 encoder against network: {h1}.  Q = {q:.2f} ({qci[0]:.2f} to {qci[1]:.2f})")
    print("   encoder means " + ", ".join(f"{e} {m:.1f}" for e, m in zip(ENC, me)) +
          "; network means " + ", ".join(f"{n} {m:.1f}" for n, m in zip(NETS, mn)))
    print(f"   best minus worst: encoder {gap:.1f} points{' (small, under 5)' if gap < 5 else ''}, "
          f"network {mn.max() - mn.min():.1f} points")
    print(f"   descriptive, three fixed encoders only: Q = {q3:.2f} ({q3ci[0]:.2f} to {q3ci[1]:.2f})")

    # H2: is there one encoder that is good enough on accuracy and time at every budget?
    def winners(a, t):       # [encoder, budget, ...]
        return ((a >= a.max(0) - ACC_MARGIN) & (t <= t.min(0) + TIME_MARGIN)).all(1)

    grid = lambda src: np.array([[src((e, "wide", b)) for b in budgets] for e in ENC])
    w0 = winners(grid(lambda c: acc[c].mean()), grid(lambda c: tmed[c]))
    wb = winners(grid(lambda c: boot[c]), grid(lambda c: tboot[c]))      # [encoder, resample]
    none = float((~wb.any(0)).mean())
    share = {e: float(wb[i].mean()) for i, e in enumerate(ENC)}
    top = max(share, key=share.get)
    h2 = "TRADE-OFF" if none >= 0.95 else f"WINNER: {top}" if share[top] >= 0.95 else "UNRESOLVED"
    out["H2"] = dict(verdict=h2, no_winner_share=none, win_share=share,
                     point_estimate_winner=[e for i, e in enumerate(ENC) if w0[i]])
    print(f"\nH2 frontier: {h2}.  No winner in {100 * none:.0f}% of resamples; wins: " +
          ", ".join(f"{e} {100 * s:.0f}%" for e, s in share.items()) +
          f".  In the data as measured: {[e for i, e in enumerate(ENC) if w0[i]] or 'no winner'}")
    for name, src in (("best accuracy", acc), ("shortest time", None)):
        g = grid(lambda c: acc[c].mean()) if src else -grid(lambda c: tmed[c])
        print(f"   {name} by budget: " + ", ".join(f"{b}: {ENC[i]}" for b, i in zip(budgets, g.argmax(0))))

    # H3: learned against the best fixed encoder, chosen on validation
    fixed = max(ENC[:3], key=lambda e: R[(e, "wide", KEY)]["val"].mean())
    a, b = ("learned", "wide", KEY), (fixed, "wide", KEY)
    diff, dci = float(acc[a].mean() - acc[b].mean()), ci(boot[a] - boot[b])
    h3 = "NOT MATCHED" if not R[a]["matched"] else "SUPPORTED" if dci[0] > 0 else \
         "REFUTED" if dci[1] < 0 else "UNRESOLVED"
    out["H3"] = dict(verdict=h3, best_fixed=fixed, difference=diff, ci=dci)
    print(f"\nH3 learned minus {fixed}: {h3}.  {diff:+.1f} points ({dci[0]:+.1f} to {dci[1]:+.1f})")

    # Context only: the non-spiking baseline on session 3
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from encoders import scale_emg
    Z = scale_emg(d["X"], person, split == "train")
    F = np.log(np.abs(Z).reshape(len(Z), 4, T // 4, 8).mean(axis=2).reshape(len(Z), -1) + 1e-3)
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(F[split == "train"], y[split == "train"])
    ok = 100 * (m.predict(F[split == "test"]) == y[split == "test"])[rows].mean(1)
    bci = ci(ok[ip].mean(1))
    out["baseline"] = dict(accuracy=float(ok.mean()), ci=bci)
    print(f"\nContext: non-spiking amplitude baseline {ok.mean():.1f}% ({bci[0]:.1f} to {bci[1]:.1f}), "
          f"analog input to the main network {acc[('analog', 'wide', 0)].mean():.1f}%")
    Path("results/verdicts.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
