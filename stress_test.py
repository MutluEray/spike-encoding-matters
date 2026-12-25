"""Are the E23 verdicts real, or would the rules say the same about noise?

Post hoc and descriptive: written after session 3 was scored. It changes no verdict.
Trains nothing; uses the stored fits.   Run:  python3 stress_test.py
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from analyse import ACC_MARGIN, ENC, KEY, NETS, TIME_MARGIN, ci, load

N = 5000


def main():
    d = np.load("data/pinch_trials.npz")
    y, split = d["y"], d["split"]
    pt = d["person"][split == "test"]
    rows = np.array([np.flatnonzero(pt == p) for p in np.unique(pt)])
    P = len(rows)
    plan = json.loads(Path("results/plan.json").read_text())
    budgets = plan["budgets"]
    R = {}
    for f in Path("results/fits").glob("*.json"):
        r = json.loads(f.read_text())
        if r["seed"] < 100 and r["enc"] in ENC:
            r["name"] = f.stem
            L = load(r, y, split)
            R.setdefault((r["enc"], r["net"], r["budget"]), []).append(
                (100 * L["ok"][rows].mean(1), L["t"][rows], L["spikes"]))
    acc = {c: np.mean([v[0] for v in L], 0) for c, L in R.items()}                  # [person]
    tim = {c: np.concatenate([v[1] for v in L], 1) for c, L in R.items()}           # [person, trials x seeds]
    rng = np.random.default_rng(5)
    ip = rng.integers(0, P, (N, P))
    out = {}

    M = np.array([[acc[(e, n, KEY)] for n in NETS] for e in ENC])                   # [enc, net, person]
    A, W = M.mean(1), M.mean(0)

    def shuffled_p(X):
        """Shuffle the labels within each person: how often is the spread of means as large?"""
        real = X.mean(1).std(ddof=1)
        null = np.array([np.take_along_axis(X, rng.random(X.shape).argsort(0), 0).mean(1).std(ddof=1)
                         for _ in range(N)])
        return float(real), float(np.median(null)), float((1 + (null >= real - 1e-9).sum()) / (N + 1))

    print("1. H1: is each effect larger than chance? (labels shuffled within person)")
    for name, X in (("encoder", A), ("encoder, three fixed only", A[:3]), ("network", W)):
        real, null, p = shuffled_p(X)
        out[f"spread_{name}"] = dict(sd=real, chance_sd=null, p=p)
        print(f"   {name:26s} SD of means {real:.2f} points, by chance {null:.2f}, p = {p:.4f}")

    print("\n2. Paired differences at 240 spikes, averaged over the three networks")
    pairs = list(combinations(range(len(ENC)), 2))
    D = np.array([A[i] - A[j] for i, j in pairs])
    bd = D[:, ip].mean(2)                                                            # [pair, resample]
    se = bd.std(1)
    crit = np.percentile((np.abs(bd - D.mean(1)[:, None]) / se[:, None]).max(0), 95)   # covers all six at once
    for k, (i, j) in enumerate(pairs):
        m, lo, hi = D[k].mean(), D[k].mean() - crit * se[k], D[k].mean() + crit * se[k]
        out[f"{ENC[i]}-{ENC[j]}"] = dict(diff=float(m), simultaneous_ci=[float(lo), float(hi)])
        print(f"   {ENC[i]:8s}- {ENC[j]:8s} {m:+5.1f} ({lo:+5.1f} to {hi:+5.1f}){'  *' if lo * hi > 0 else ''}")
    ps = A.mean(0).std(ddof=1)
    print(f"   * interval excludes zero, all six covered together. SD between people: {ps:.1f} points")

    print("\n3. H2: how often does the rule say 'no winner' when the encoders are interchangeable?")
    G = np.array([[acc[(e, "wide", b)] for b in budgets] for e in ENC])              # [enc, budget, person]
    Tm = np.array([[tim[(e, "wide", b)] for b in budgets] for e in ENC])             # [enc, budget, person, trial]

    def no_winner(g, t):
        a, m = g.mean(2), np.median(t.reshape(*t.shape[:2], -1), axis=2)
        return not ((a >= a.max(0) - ACC_MARGIN) & (m <= m.min(0) + TIME_MARGIN)).all(1).any()

    cnt, k = 0, 1000
    for _ in range(k):
        o = rng.random((len(ENC), P)).argsort(0)                                     # one shuffle per person
        cnt += no_winner(np.take_along_axis(G, o[:, None, :], 0),
                         np.take_along_axis(Tm, o[:, None, :, None], 0))
    out["H2_no_winner_by_chance"] = cnt / k
    print(f"   in {100 * cnt / k:.0f}% of shuffles. Near 95% or more would mean the rule could hardly fail.")

    print("\n4. Does the order of the encoders hold from validation to session 3? (main network)")
    V = {c: np.mean([json.loads(f.read_text())["val_acc"] for f in Path("results/fits").glob(
        f"{c[0]}?_{c[1]}_b{c[2]}_*_s[0-9].json")]) for c in acc if c[1] == "wide"}
    for i, b in enumerate(budgets):
        val = sorted(ENC, key=lambda e: -V[(e, "wide", b)])
        tst = sorted(ENC, key=lambda e: -acc[(e, "wide", b)].mean())
        sp = ", ".join(f"{e} {np.mean([v[2] for v in R[(e, 'wide', b)]]) / b - 1:+.0%}" for e in ENC)
        print(f"   {b:4d}: validation {' > '.join(val)} | session 3 {' > '.join(tst)} | spikes over budget: {sp}")

    print("\n5. Do more spikes help? Session 3, 480 minus 120 spikes")
    if 120 in budgets:
        for e in ENC:
            x = acc[(e, "wide", 480)] - acc[(e, "wide", 120)]
            lo, hi = ci(x[ip].mean(1))
            out[f"480-120 {e}"] = [float(x.mean()), lo, hi]
            print(f"   {e:8s} {x.mean():+.1f} ({lo:+.1f} to {hi:+.1f})")
    Path("results/stress_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
