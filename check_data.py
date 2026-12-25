"""Gate 1 and half of gate 3 for E23: is the Pinch EMG set what we expect, and is it learnable?

Reads Pinch.zip in place (nothing is unpacked), checks the MD5, cuts the recordings
into trials (first 240 samples each, no padding), writes data/pinch_trials.npz, then scores a simple non-spiking baseline
on the VALIDATION trials only. Session 3 is the test set and is never scored here.

Run:  python3 check_data.py
"""
import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

MD5 = "57b8002da1bfffabc60cfda47f67fe29"  # as listed on Zenodo record 3194792
FS = 200                # Hz
T = 240                 # samples used per trial, counted from the labelled start
N_PEOPLE, N_SESSIONS, N_GESTURES, N_REPS = 22, 3, 4, 5
BASELINE_FLOOR = 0.40   # chance is 0.25
REST_NAMES = {"none", "rest", "relax", "0", "-1", "0.0", "-1.0", "nan", ""}


def load_zip(path):
    """Return {(person, session): (emg [n, 8], labels [n] as str)}."""
    recs = {}
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".npy") and "__MACOSX" not in n]
        print(f"{len(names)} .npy files, for example: {names[:2]}")
        parts = {}
        for n in names:
            stem = Path(n).stem.lower()
            kind = "emg" if stem.endswith("emg") else "ann" if stem.endswith("ann") else None
            if kind is None:
                print(f"  skipped (neither _emg nor _ann): {n}")
                continue
            ids = re.findall(r"\d+", stem)
            if len(ids) < 2:  # person number may sit in the folder name
                ids = re.findall(r"\d+", n.lower())
            if len(ids) < 2:
                sys.exit(f"STOP: cannot read person and session numbers from {n}")
            key = (int(ids[-2]), int(ids[-1]))
            if kind in parts.setdefault(key, {}):
                sys.exit(f"STOP: two {kind} files map to person/session {key}: {n}")
            try:
                parts[key][kind] = np.load(io.BytesIO(z.read(n)), allow_pickle=False)
            except ValueError as e:
                sys.exit(f"STOP: {n} is not a plain array ({e}). Send me this line.")
    for key, p in sorted(parts.items()):
        if set(p) != {"emg", "ann"}:
            sys.exit(f"STOP: person/session {key} has only {sorted(p)}")
        emg = np.squeeze(p["emg"]).astype(np.float32)
        if emg.ndim != 2 or 8 not in emg.shape:
            sys.exit(f"STOP: unexpected EMG shape {emg.shape} for {key}")
        if emg.shape[1] != 8:
            emg = emg.T
        ann = np.squeeze(p["ann"])
        lab = np.array([a.decode() if isinstance(a, bytes) else str(a) for a in ann.tolist()])
        if len(lab) != len(emg):
            sys.exit(f"STOP: {key} has {len(emg)} samples but {len(lab)} labels")
        recs[key] = (emg, lab)
    return recs


def runs(lab):
    """Start, end and label of each stretch with a constant label."""
    cut = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    a = np.r_[0, cut]
    b = np.r_[cut, len(lab)]
    return [(int(i), int(j), str(lab[i])) for i, j in zip(a, b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="Pinch.zip")
    ap.add_argument("--out", default="data/pinch_trials.npz")
    args = ap.parse_args()

    raw = Path(args.zip).read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    print(f"MD5 {md5}  {'matches Zenodo' if md5 == MD5 else 'DOES NOT MATCH ' + MD5}")
    if md5 != MD5:
        sys.exit("STOP: download the file again.")

    recs = load_zip(args.zip)
    print(f"people: {len({k[0] for k in recs})}, recordings: {len(recs)}")
    all_runs = {k: runs(v[1]) for k, v in recs.items()}
    n_runs = Counter(r[2] for rr in all_runs.values() for r in rr)
    print(f"labels and number of stretches: {dict(n_runs)}")
    rest = [l for l in n_runs if l.strip().lower() in REST_NAMES]
    if len(rest) != 1:
        rest = [n_runs.most_common(1)[0][0]]
        print(f"  no obvious rest label; taking the most frequent one: {rest[0]!r}")
    rest = rest[0]
    gestures = sorted(l for l in n_runs if l != rest)

    X, y, person, session, rep, lengths, bad = [], [], [], [], [], [], []
    for (p, s), rr in sorted(all_runs.items()):
        seen = Counter()
        for a, b, l in rr:
            if l == rest:
                continue
            seen[l] += 1
            n = b - a
            lengths.append(n)
            if n < T:       # never padded: padding would leak the trial length
                bad.append((p, s, l, seen[l], n))
                continue
            X.append(recs[(p, s)][0][a:a + T])
            y.append(gestures.index(l))
            person.append(p)
            session.append(s)
            rep.append(seen[l])
    X = np.stack(X)
    y, person, session, rep = map(np.array, (y, person, session, rep))
    lengths = np.array(lengths)
    print(f"trials: {len(X)}; labelled length min/median/max = "
          f"{lengths.min()}/{int(np.median(lengths))}/{lengths.max()} samples; first {T} used")
    names = np.array([l for rr in all_runs.values() for _, _, l in rr])
    size = np.array([b - a for rr in all_runs.values() for a, b, _ in rr])
    med = {g: int(np.median(size[names == g])) for g in gestures}
    print(f"  median length per gesture: {med}")
    r = size[names == rest]
    print(f"  rest stretches min/median/max = {r.min()}/{int(np.median(r))}/{r.max()} samples "
          f"(the record says 1 s of rest and 2 s of gesture at {FS} Hz)")
    print(f"EMG range {X.min():.3g} to {X.max():.3g}; "
          f"flat electrodes: {int((X.std(axis=1) == 0).sum())} trial-electrode pairs; "
          f"non-finite values: {int((~np.isfinite(X)).sum())}")

    cells = Counter(zip(person.tolist(), session.tolist(), y.tolist()))
    want = N_PEOPLE * N_SESSIONS * N_GESTURES * N_REPS
    problems = []
    if len(X) != want:
        problems.append(f"{len(X)} trials, expected {want}")
    if len(gestures) != N_GESTURES:
        problems.append(f"{len(gestures)} gestures: {gestures}")
    if len(set(person.tolist())) != N_PEOPLE:
        problems.append(f"{len(set(person.tolist()))} people")
    if sorted(set(session.tolist())) != [1, 2, 3]:
        problems.append(f"session numbers {sorted(set(session.tolist()))}")
    odd = {k: v for k, v in cells.items() if v != N_REPS}
    if odd:
        problems.append(f"{len(odd)} person/session/gesture cells without {N_REPS} repetitions, "
                        f"e.g. {list(odd.items())[:3]}")
    if bad:
        problems.append(f"{len(bad)} trials under {T} samples, e.g. {bad[:3]}")
    if not np.isfinite(X).all():
        problems.append("non-finite EMG values")

    split = np.where(session == 3, "test", np.where(rep == N_REPS, "val", "train"))
    print("GATE 1:", "PASS" if not problems else "FAIL")
    for q in problems:
        print("  -", q)
    if problems:
        sys.exit("STOP: send me this output before going on.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, y=y, person=person, session=session, rep=rep,
                        split=split, gestures=np.array(gestures))
    print(f"split: {dict(Counter(split.tolist()))}; saved {out}")

    # Half of gate 3: non-spiking baseline, validation trials only
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import balanced_accuracy_score
    from encoders import scale_emg
    Z = scale_emg(X, person, split == "train")
    F = np.log(np.abs(Z).reshape(len(Z), 4, T // 4, 8).mean(axis=2).reshape(len(Z), -1) + 1e-3)
    tr, va = split == "train", split == "val"
    pred = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(F[tr], y[tr]).predict(F[va])
    acc = balanced_accuracy_score(y[va], pred)
    ok = acc >= BASELINE_FLOOR
    print(f"baseline (amplitude + linear discriminant), validation balanced accuracy: "
          f"{100 * acc:.1f}% (chance 25%, floor {100 * BASELINE_FLOOR:.0f}%)")
    print("GATE 3, baseline half:", "PASS" if ok else "FAIL")
    Path("results").mkdir(exist_ok=True)
    Path("results/gate1.json").write_text(json.dumps(dict(
        md5=md5, trials=len(X), gestures=gestures, rest_label=rest,
        window_samples=T, length_min_median_max=[int(lengths.min()), int(np.median(lengths)), int(lengths.max())],
        median_length_per_gesture=med, rest_median=int(np.median(r)),
        baseline_val_balanced_accuracy=float(acc), gate1=True, gate3_baseline=bool(ok)), indent=2))


if __name__ == "__main__":
    main()
