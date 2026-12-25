"""Every training run of E23, in one resumable script.

Order: time 8 fits -> fix the size of the study on time alone -> tuning -> gates 3 and 4
-> main frontier, yardstick networks, analog reference.

Only VALIDATION numbers are printed. Session 3 outputs are stored unscored for analyse.py.
Stop with Ctrl-C at any time; the same command continues where it stopped.

Run:  python3 train.py            (add --workers 6 to use more cores)
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

FITS = Path("results/fits")
LRS = (0.001, 0.005)
KEY = 240                      # budget used for tuning, H1 and H3
TUNE_SEED = 100                # tuning never shares a seed with the reported runs
MAX_EPOCHS, BATCH = 60, 64
SKIP = 40                      # the loss ignores the first 40 steps
LIMIT_MIN = 90
ENCODERS = ("rate", "latency", "delta", "learned")
_D = {}


def fid(j):
    return f"{j['enc']}{j['opt']}_{j['net']}_b{j['budget']}_lr{j['lr']}_s{j['seed']}"


def job(enc, opt, net, budget, lr, seed):
    return dict(enc=enc, opt=opt, net=net, budget=budget, lr=lr, seed=seed)


def data():
    if not _D:
        import encoders as E
        d = np.load("data/pinch_trials.npz")
        Z = E.scale_emg(d["X"], d["person"], d["split"] == "train")
        _D.update(Z=Z, y=d["y"], split=d["split"], const=E.fit_constants(Z[d["split"] == "train"]),
                  cal={(c["encoder"], c["option"], c["budget"]): c
                       for c in json.loads(Path("results/calibration.json").read_text())})
    return _D


def balanced(pred, y):
    return float(np.mean([(pred[y == k] == k).mean() for k in range(4)]))


def fit(j):
    """One training run. Returns a small record; per-trial outputs go to disk."""
    path = FITS / (fid(j) + ".json")
    if path.exists():
        return json.loads(path.read_text())
    import torch
    import torch.nn.functional as F
    import encoders as E
    from learned_encoder import KERNELS, LearnedEncoder, spike_penalty
    from snn import Net
    torch.set_num_threads(1)
    torch.manual_seed(j["seed"])
    t0, d = time.time(), data()
    if j["enc"] in E.ENCODE:
        c = d["cal"][(j["enc"], j["opt"], j["budget"])]
        X = E.ENCODE[j["enc"]](d["Z"], c["knob"], c["settings"], d["const"], j["seed"]).astype(np.float32)
    elif j["enc"] == "analog":
        X = E.split_sign(d["Z"])
    else:
        X = d["Z"]
    X, y = torch.from_numpy(X), torch.from_numpy(d["y"]).long()
    tr, va, te = (torch.from_numpy(np.flatnonzero(d["split"] == s)) for s in ("train", "val", "test"))

    net = Net(j["net"])
    enc = LearnedEncoder(KERNELS[j["opt"]]) if j["enc"] == "learned" else None
    first = tr[torch.randperm(len(tr))[:128]]
    if enc is not None:
        enc.data_scale(X[first], j["budget"])
    with torch.no_grad():
        net.data_scale(enc(X[first]) if enc is not None else X[first])
    params = list(net.parameters()) + (list(enc.parameters()) if enc is not None else [])
    opt = torch.optim.Adam(params, lr=j["lr"])

    def run(idx):
        s = enc(X[idx]) if enc is not None else X[idx]
        o, h = net(s)
        return s, o, h

    def loss_of(o, t):
        o = o[:, SKIP:]
        return F.cross_entropy(o.reshape(-1, 4), t.repeat_interleave(o.shape[1]))

    def evaluate(idx):
        with torch.no_grad():
            s, o, h = run(idx)
        return s, o, h, float(loss_of(o, y[idx])), balanced(o[:, -1].argmax(1).numpy(), y[idx].numpy())

    best, mark, since, stop = None, np.inf, 0, "epoch cap"
    for ep in range(1, MAX_EPOCHS + 1):
        for idx in tr[torch.randperm(len(tr))].split(BATCH):
            s, o, _ = run(idx)
            loss = loss_of(o, y[idx])
            if enc is not None:
                loss = loss + spike_penalty(s, j["budget"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        _, _, _, vl, va_acc = evaluate(va)
        miss = 0.0
        if enc is not None:
            with torch.no_grad():
                miss = abs(float(enc(X[tr]).sum((1, 2)).mean()) / j["budget"] - 1)
        # a learned encoder inside the 20% spike tolerance always beats one outside it
        rank = (miss > 0.20, miss if miss > 0.20 else 0.0, vl)
        if np.isfinite(vl) and (best is None or rank < best[0]):
            best = (rank, ep, va_acc, vl, [p.detach().clone() for p in params])
        if vl < 0.99 * mark:
            mark, since = vl, 0
        else:
            since += 1
        if va_acc >= 0.95 and miss <= 0.20:
            stop = "success"
            break
        if ep >= 10 and max(va_acc, best[2] if best else 0) < 0.30:
            stop = "stuck at chance"
            break
        if since >= 8:
            stop = "stall"
            break
    if best is not None:
        with torch.no_grad():
            for p, b in zip(params, best[4]):
                p.copy_(b)

    keep = {}
    for name, idx in (("val", va), ("test", te)):
        s, o, h, _, _ = evaluate(idx)
        p, c = torch.softmax(o, 2).max(2)
        keep.update({f"{name}_conf": p.numpy().astype(np.float16), f"{name}_pred": c.numpy().astype(np.uint8),
                     f"{name}_in": s.sum((1, 2)).numpy(), f"{name}_hidden": torch.stack(h, 1).numpy()})
    if enc is not None:      # the demo needs these; fixed encoders can be recomputed at any time
        with torch.no_grad():
            keep["test_spikes"] = np.packbits(enc(X[te]).numpy().astype(np.uint8))
    with torch.no_grad():
        s_tr = float((enc(X[tr]) if enc is not None else X[tr]).sum((1, 2)).mean())
    np.savez_compressed(FITS / (fid(j) + ".npz"), **keep)
    rec = dict(j, val_acc=best[2] if best else 0.25, val_loss=best[3] if best else None,
               best_epoch=best[1] if best else 0, epochs=ep, stop=stop, train_spikes=s_tr,
               matched=j["enc"] == "analog" or abs(s_tr / j["budget"] - 1) <= 0.20,
               hidden_spikes=float(keep["val_hidden"].sum(1).mean()), seconds=time.time() - t0)
    path.write_text(json.dumps(rec))     # written last: marks the fit as complete
    return rec


def run_all(pool, jobs, title):
    t0, out = time.time(), []
    print(f"\n{title}: {len(jobs)} fits", flush=True)
    for i, r in enumerate(pool.imap_unordered(fit, jobs), 1):
        out.append(r)
        print(f"  {i:3d}/{len(jobs)} {fid(r):42s} val {100 * r['val_acc']:5.1f}%  "
              f"spikes {r['train_spikes']:5.0f}{' ' if r['matched'] else '!'} hidden {r['hidden_spikes']:6.0f}  "
              f"ep {r['epochs']:2d} {r['stop']:15s} {r['seconds']:4.0f} s", flush=True)
    print(f"  {(time.time() - t0) / 60:.1f} min")
    return out


def pick(recs):
    """Best validation accuracy, then lower loss; matched spike counts come first."""
    return max(recs, key=lambda r: (r["matched"], r["val_acc"], -(r["val_loss"] or 9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    FITS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        tune = [job(e, o, "wide", KEY, lr, TUNE_SEED) for o in range(4) for lr in LRS for e in ENCODERS]
        first = run_all(pool, tune[:8], "Timing (also counts as tuning)")

        plan_file = Path("results/plan.json")
        if plan_file.exists():
            plan = json.loads(plan_file.read_text())
        else:
            sec = float(np.mean([r["seconds"] for r in first]))
            for plan in (dict(seeds=5, budgets=[30, 60, 120, 240, 480]),
                         dict(seeds=3, budgets=[30, 60, 120, 240, 480]),
                         dict(seeds=3, budgets=[60, 240, 480])):
                n, b = plan["seeds"], len(plan["budgets"])
                left = 24 + 4 * b * n + 16 + 8 * n + 2 + n
                plan["projected_min"] = sec * left / a.workers / 60
                print(f"{n} seeds, {b} budgets: {left} more fits, about {plan['projected_min']:.0f} min")
                if plan["projected_min"] <= LIMIT_MIN:
                    break
            plan_file.write_text(json.dumps(plan))
        seeds, budgets = range(plan["seeds"]), plan["budgets"]
        print(f"PLAN: {plan['seeds']} seeds, budgets {budgets} (decided on time alone)")

        tuned = first + run_all(pool, tune[8:], "Tuning")
        ref = run_all(pool, [job("analog", 0, "wide", 0, lr, TUNE_SEED) for lr in LRS], "Analog reference, tuning")
        win = {e: pick([r for r in tuned if r["enc"] == e]) for e in ENCODERS}
        rwin = pick(ref)
        for e, r in win.items():
            print(f"  chosen {e:8s} option {r['opt']} lr {r['lr']}  val {100 * r['val_acc']:.1f}%")
        g3 = rwin["val_acc"] >= 0.40
        g4 = sum(r["val_acc"] >= 0.35 for r in win.values()) >= 2
        print(f"GATE 3, network half: {'PASS' if g3 else 'FAIL'} (analog input {100 * rwin['val_acc']:.1f}%, floor 40%)")
        print(f"GATE 4: {'PASS' if g4 else 'FAIL'}")
        if not (g3 and g4):
            print("STOP: send me this output before going on.")
            return
        Path("results/chosen.json").write_text(json.dumps(dict(encoders=win, analog=rwin), indent=1))

        run_all(pool, [job(e, win[e]["opt"], "wide", b, win[e]["lr"], s)
                       for s in seeds for b in budgets for e in ENCODERS], "Main frontier")
        yt = run_all(pool, [job(e, win[e]["opt"], n, KEY, lr, TUNE_SEED)
                            for n in ("deep", "recurrent") for lr in LRS for e in ENCODERS], "Yardstick networks, tuning")
        best = {(e, n): pick([r for r in yt if r["enc"] == e and r["net"] == n])["lr"]
                for e in ENCODERS for n in ("deep", "recurrent")}
        run_all(pool, [job(e, win[e]["opt"], n, KEY, lr, s) for s in seeds for (e, n), lr in best.items()],
                "Yardstick networks")
        run_all(pool, [job("analog", 0, "wide", 0, rwin["lr"], s) for s in seeds], "Analog reference")
    recs = [json.loads(p.read_text()) for p in FITS.glob("*.json")]
    print(f"\nDONE: {len(recs)} fits, {sum(r['stop'] == 'stuck at chance' for r in recs)} stuck at chance, "
          f"{sum(not r['matched'] for r in recs)} off their spike budget, {(time.time() - t0) / 60:.0f} min this session")


if __name__ == "__main__":
    main()
