"""Gate 2 for E23: shape, zero-or-one output, causality and spike budgets of every encoder.

Uses training trials for calibration and reports validation counts beside them. No labels,
no session 3.

Run after check_data.py:  python3 check_encoders.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import encoders as E

CUTS = (57, 120, 203)   # deliberately not all on frame borders


def causal(encode, Z, rng):
    """Replace everything from step c on; spikes before c must not change."""
    base = encode(Z)
    for c in CUTS:
        W = Z.copy()
        W[:, c:] = 3 * rng.standard_normal(W[:, c:].shape)
        if not np.array_equal(encode(W)[:, :c], base[:, :c]):
            return False
    return True


def main():
    t0 = time.time()
    d = np.load("data/pinch_trials.npz")
    split = d["split"]
    Z = E.scale_emg(d["X"], d["person"], split == "train")
    Ztr, Zva = Z[split == "train"], Z[split == "val"]
    const = E.fit_constants(Ztr)
    rng = np.random.default_rng(1)
    few = Ztr[rng.choice(len(Ztr), min(40, len(Ztr)), replace=False)]
    fails, table = [], []

    print(f"{'encoder':8s} {'option':42s} " + " ".join(f"{b:>13d}" for b in E.BUDGETS) + "  causal")
    for name, opts in E.OPTIONS.items():
        for i, opt in enumerate(opts):
            cells, ok_c = [], True
            for b in E.BUDGETS:
                knob, m = E.calibrate(name, opt, b, Ztr, const)
                f = lambda Q: E.ENCODE[name](Q, knob, opt, const)
                Sv = f(Zva)
                mv = float(Sv.sum() / len(Zva))
                if Sv.shape[1:] != (E.T, E.N_LINES) or not set(np.unique(Sv)) <= {0, 1}:
                    fails.append(f"{name} {opt}: bad output shape or values")
                good = abs(m - b) <= E.TOL * b
                if not good:
                    fails.append(f"{name} {opt}: {m:.0f} spikes for a budget of {b}")
                c = causal(f, few, rng)
                ok_c &= c
                cells.append(f"{m:5.0f}/{mv:<5.0f}{' ' if good else '!'} ")
                table.append(dict(encoder=name, option=i, settings=opt, budget=b, knob=knob,
                                  train_spikes=m, val_spikes=mv, within_tolerance=bool(good), causal=bool(c)))
            if not ok_c:
                fails.append(f"{name} {opt}: uses future samples")
            print(f"{name:8s} {str(opt):42s} " + " ".join(f"{c:>13s}" for c in cells) + f"  {'yes' if ok_c else 'NO'}")
    print("cells: mean spikes per trial, train/validation; ! = more than 10% off budget")

    try:
        import torch
        from learned_encoder import KERNELS, LearnedEncoder
        torch.manual_seed(0)
        for k in KERNELS:
            net = LearnedEncoder(k)
            f = lambda Q: net(torch.from_numpy(Q)).detach().numpy()
            S = f(few)
            ok = S.shape[1:] == (E.T, E.N_LINES) and set(np.unique(S)) <= {0.0, 1.0} and causal(f, few, rng)
            if not ok:
                fails.append(f"learned kernel {k}: shape, values or causality")
            print(f"learned  kernel {k:2d}: {'ok' if ok else 'FAIL'}, {S.sum() / len(few):.0f} spikes per trial "
                  f"before training, {net.mults_per_step} multiplications per step")
        print(f"torch {torch.__version__}")
    except ImportError:
        fails.append("PyTorch is not installed, learned encoder not checked")

    Path("results").mkdir(exist_ok=True)
    Path("results/calibration.json").write_text(json.dumps(table, indent=1))
    print("GATE 2:", "PASS" if not fails else "FAIL", f"({time.time() - t0:.0f} s)")
    for q in fails:
        print("  -", q)
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
