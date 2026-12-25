"""Writes demo_data.js for the interactive demo on the project page.

Trials are chosen by a fixed rule, not by hand: the people with the highest, median and
lowest mean accuracy over the four encoders (main network, 240 spikes), first repetition
of each gesture in session 3, networks trained with seed 0.

The learned encoder's spikes were not stored the first time, so its seed-0 fits are run
again into results/demo_fits and compared with the originals. No reported number changes.

Run:  python3 export_demo.py
"""
import base64
import json
from pathlib import Path

import numpy as np

import encoders as E
import train
from analyse import ENC, KEY, NETS, load

b64 = lambda a: base64.b64encode(np.asarray(a, np.uint8).tobytes()).decode()


def main():
    d = np.load("data/pinch_trials.npz")
    V = json.loads(Path("results/verdicts.json").read_text())
    chosen = json.loads(Path("results/chosen.json").read_text())["encoders"]
    budgets = V["plan"]["budgets"]
    y, split = d["y"], d["split"]
    te = np.flatnonzero(split == "test")
    people = np.unique(d["person"][te])

    score = np.mean([V["cells"][f"{e}|wide|{KEY}"]["person_accuracy"] for e in ENC], 0)
    order = np.argsort(-score, kind="stable")
    who = [("Highest accuracy", order[0]), ("Middle", order[len(order) // 2]), ("Lowest accuracy", order[-1])]
    trials = []
    for label, k in who:
        for g in range(4):
            i = np.flatnonzero((d["person"][te] == people[k]) & (y[te] == g) & (d["rep"][te] == 1))[0]
            trials.append(dict(who=label, gesture=g, i=int(i), emg=b64(np.round(d["X"][te[i]]).astype(int) + 128)))

    train.FITS.mkdir(parents=True, exist_ok=True)
    original, again = train.FITS, Path("results/demo_fits")
    again.mkdir(parents=True, exist_ok=True)
    data = train.data()
    runs = {}
    for e in ENC:
        for b in budgets:
            c = chosen[e]
            j = train.job(e, c["opt"], "wide", b, c["lr"], 0)
            name = train.fid(j)
            z = np.load(original / f"{name}.npz")
            if e == "learned":
                print(f"learned encoder, budget {b}: training again ...", flush=True)
                train.FITS = again
                train.fit(j)
                train.FITS = original
                old, z = z, np.load(again / f"{name}.npz")
                same = (old["test_pred"][:, -1] == z["test_pred"][:, -1]).mean()
                print(f"   same final answer as the original fit on {100 * same:.1f}% of session 3 trials")
                S = np.unpackbits(z["test_spikes"])[:len(te) * E.T * E.N_LINES].reshape(len(te), E.T, E.N_LINES)
                rec = decisions(z, y, split)
            else:
                k = data["cal"][(e, c["opt"], b)]
                S = E.ENCODE[e](data["Z"], k["knob"], k["settings"], data["const"], 0)[te]
                rec = load(dict(name=name), y, split)
            for t in trials:
                i = t["i"]
                conf = np.round(z["test_conf"][i].astype(float) * 63).astype(np.uint8)
                runs[f"{trials.index(t)}|{e}|{b}"] = dict(
                    s=b64(np.packbits(S[i].astype(np.uint8))), n=int(S[i].sum()),
                    c=b64(conf * 4 + z["test_pred"][i]), cut=round(float(rec["cut"]), 2),
                    t=int(rec["t"][i]), a=int(rec["answer"][i]))
    scores = {k: [round(v) for v in c["person_accuracy"]] for k, c in V["cells"].items() if not k.startswith("analog")}
    out = dict(T=E.T, budgets=budgets, key=KEY, encoders=list(ENC), nets=list(NETS), trials=trials, runs=runs,
               scores=scores, baseline=round(V["baseline"]["accuracy"], 1))
    f = Path("demo_data.js")
    f.write_text("window.DEMO = " + json.dumps(out, separators=(",", ":")) + ";\n")
    right = {e: sum(runs[f"{i}|{e}|{KEY}"]["a"] == t["gesture"] for i, t in enumerate(trials)) for e in ENC}
    print(f"\nWrote {f} ({f.stat().st_size / 1e3:.0f} kB). Right answers on the {len(trials)} demo trials at {KEY} spikes: {right}")


def decisions(z, y, split):
    """Same rule as analyse.load, for a fit stored in another folder."""
    import analyse
    real = np.load
    analyse.np.load = lambda *_a, **_k: z
    try:
        return load(dict(name=""), y, split)
    finally:
        analyse.np.load = real


if __name__ == "__main__":
    main()
